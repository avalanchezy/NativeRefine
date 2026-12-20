"""Frozen-feature, scale-null spatial depth adapter probe."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from round2.data.adapters import load_case
from round2.data.contracts import ObservationBatch, Prediction
from round2.data.manifest import validate_roles
from scale_probe import SCORE_METRICS, _load_native, score_prediction


PATCH_SIZE = 14
OBSERVABLE_CHANNELS = 9
FEATURE_CHANNELS = 96
INPUT_CHANNELS = OBSERVABLE_CHANNELS + FEATURE_CHANNELS
DELTA_HALF_RANGE = 0.175
STD_FLOOR = 1e-6
ARMS = ("semantic", "rgb_patch", "shuffled")
OBSERVABLE_NAMES = (
    "native_log_depth_mean",
    "native_log_depth_std",
    "native_confidence_mean",
    "native_confidence_std",
    "rgb_r_mean",
    "rgb_g_mean",
    "rgb_b_mean",
    "patch_center_x",
    "patch_center_y",
)


@dataclass(frozen=True)
class ChannelStats:
    mean: torch.Tensor
    std: torch.Tensor
    fit_groups: tuple[str, ...]
    fit_windows: int

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        shape = [1] * values.ndim
        shape[-3] = len(self.mean)
        mean = self.mean.to(device=values.device, dtype=values.dtype).reshape(shape)
        std = self.std.to(device=values.device, dtype=values.dtype).reshape(shape)
        return (values - mean) / std


@dataclass(frozen=True)
class PatchTargets:
    raw: torch.Tensor
    centered: torch.Tensor
    valid_counts: torch.Tensor


@dataclass(frozen=True)
class PreparedWindow:
    inputs: torch.Tensor
    target: torch.Tensor
    valid_counts: torch.Tensor
    case_id: str
    group: str


class ShapeAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 5 or values.shape[2] != INPUT_CHANNELS:
            raise ValueError("adapter inputs must be [B,V,105,Hp,Wp]")
        batch, views, _, height, width = values.shape
        raw = self.network(values.reshape(batch * views, INPUT_CHANNELS, height, width))
        return bounded_delta(raw.reshape(batch, views, height, width))


def bounded_delta(raw: torch.Tensor) -> torch.Tensor:
    """Bound and jointly center one correction field over every view and patch."""
    if raw.ndim != 4:
        raise ValueError("raw correction must be [B,V,Hp,Wp]")
    squashed = torch.tanh(raw)
    centered = squashed - squashed.mean(dim=(1, 2, 3), keepdim=True)
    return DELTA_HALF_RANGE * centered


def _batched_depth(value: torch.Tensor) -> torch.Tensor:
    return value[None] if value.ndim == 3 else value


def _pool_mean_std(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = values.reshape(-1, values.shape[-3], values.shape[-2], values.shape[-1])
    mean = F.avg_pool2d(flat, PATCH_SIZE, stride=PATCH_SIZE)
    second = F.avg_pool2d(flat.square(), PATCH_SIZE, stride=PATCH_SIZE)
    std = torch.clamp(second - mean.square(), min=0).sqrt()
    prefix = values.shape[:-3]
    result_shape = (*prefix, values.shape[-3], mean.shape[-2], mean.shape[-1])
    return mean.reshape(result_shape), std.reshape(result_shape)


def extract_observable_patches(
    observation: ObservationBatch,
    native: Prediction,
) -> torch.Tensor:
    """Create nine patch-grid channels without accepting supervision."""
    images = observation.images.float()
    depth = _batched_depth(native.depth_z).to(dtype=images.dtype, device=images.device)
    confidence = (torch.ones_like(depth) if native.confidence is None else
                  _batched_depth(native.confidence).to(dtype=images.dtype, device=images.device))
    if depth.shape[:2] != images.shape[:2] or depth.shape[-2:] != images.shape[-2:]:
        raise ValueError("RGB and native depth shapes differ")
    if confidence.shape != depth.shape:
        raise ValueError("native confidence shape must match depth")
    if not torch.isfinite(images).all():
        raise ValueError("RGB must be finite")
    if not torch.isfinite(depth).all() or torch.any(depth <= 0):
        raise ValueError("native depth must be finite and positive")
    if not torch.isfinite(confidence).all():
        raise ValueError("native confidence must be finite")

    log_mean, log_std = _pool_mean_std(depth.log().unsqueeze(2))
    confidence_mean, confidence_std = _pool_mean_std(confidence.unsqueeze(2))
    rgb_mean, _ = _pool_mean_std(images)
    batch, views, _, height, width = images.shape
    x = (2.0 * (torch.arange(width, device=images.device, dtype=images.dtype) + 0.5) / width - 1.0)
    y = (2.0 * (torch.arange(height, device=images.device, dtype=images.dtype) + 0.5) / height - 1.0)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    coordinates = torch.stack((xx, yy))[None, None].expand(batch, views, -1, -1, -1)
    coordinate_mean, _ = _pool_mean_std(coordinates)
    return torch.cat(
        (log_mean, log_std, confidence_mean, confidence_std, rgb_mean, coordinate_mean),
        dim=2,
    )


def project_rgb_patches(images: torch.Tensor, *, seed: int = 42) -> torch.Tensor:
    """Apply the fixed architecture-matched raw-RGB patch projection."""
    if images.ndim != 5 or images.shape[2] != 3:
        raise ValueError("RGB must be [B,V,3,H,W]")
    batch, views, _, height, width = images.shape
    patches = F.unfold(
        images.reshape(batch * views, 3, height, width),
        kernel_size=PATCH_SIZE,
        stride=PATCH_SIZE,
    )
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal((3 * PATCH_SIZE * PATCH_SIZE, FEATURE_CHANNELS)).astype(np.float32)
    projection /= np.float32(math.sqrt(FEATURE_CHANNELS))
    matrix = torch.from_numpy(projection).to(device=images.device, dtype=images.dtype)
    projected = patches.transpose(1, 2) @ matrix
    patch_height, patch_width = height // PATCH_SIZE, width // PATCH_SIZE
    return projected.transpose(1, 2).reshape(
        batch, views, FEATURE_CHANNELS, patch_height, patch_width,
    )


def _shuffle_semantic(features: torch.Tensor, seed: int) -> torch.Tensor:
    result = torch.empty_like(features)
    rng = np.random.default_rng(seed)
    for view in range(features.shape[1]):
        permutation = torch.as_tensor(
            rng.permutation(features.shape[-2] * features.shape[-1]),
            dtype=torch.long,
            device=features.device,
        )
        flat = features[:, view].flatten(-2)
        result[:, view] = flat.index_select(-1, permutation).reshape_as(features[:, view])
    return result


def assemble_patch_inputs(
    observation: ObservationBatch,
    native: Prediction,
    semantic: torch.Tensor,
    *,
    arm: str,
    seed: int = 42,
) -> torch.Tensor:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    observable = extract_observable_patches(observation, native)
    semantic = semantic.to(device=observable.device, dtype=observable.dtype)
    if semantic.ndim != 5 or semantic.shape[2] != FEATURE_CHANNELS:
        raise ValueError("projected semantic features must be [B,V,96,Hp,Wp]")
    if semantic.shape[:2] != observable.shape[:2] or semantic.shape[-2:] != observable.shape[-2:]:
        raise ValueError("semantic and observable patch grids differ")
    if arm == "semantic":
        feature_channels = semantic
    elif arm == "shuffled":
        feature_channels = _shuffle_semantic(semantic, seed)
    else:
        feature_channels = project_rgb_patches(observation.images.to(observable.device), seed=seed)
    return torch.cat((observable, feature_channels), dim=2)


def compute_patch_targets(
    depth_z: np.ndarray,
    valid: np.ndarray,
    native_depth: torch.Tensor,
) -> PatchTargets:
    target = torch.as_tensor(np.asarray(depth_z), dtype=torch.float64)
    mask = torch.as_tensor(np.asarray(valid), dtype=torch.bool)
    predicted = _batched_depth(native_depth.detach().cpu()).to(torch.float64)
    if target.ndim == 3:
        target, mask = target[None], mask[None]
    if target.shape != mask.shape or target.shape != predicted.shape:
        raise ValueError("GT, valid mask, and native depth shapes must match")
    support = mask & torch.isfinite(target) & (target > 0)
    if torch.any(support & (~torch.isfinite(predicted) | (predicted <= 0))):
        raise ValueError("native prediction is invalid on FIT GT support")
    log_ratio = torch.zeros_like(target)
    log_ratio[support] = target[support].log() - predicted[support].log()
    batch, views, height, width = target.shape
    kernel = torch.ones((1, 1, PATCH_SIZE, PATCH_SIZE), dtype=torch.float64)
    sums = F.conv2d(
        log_ratio.reshape(batch * views, 1, height, width), kernel, stride=PATCH_SIZE,
    )
    counts = F.conv2d(
        support.to(torch.float64).reshape(batch * views, 1, height, width),
        kernel,
        stride=PATCH_SIZE,
    )
    patch_height, patch_width = sums.shape[-2:]
    sums = sums.reshape(batch, views, patch_height, patch_width)
    counts = counts.reshape(batch, views, patch_height, patch_width)
    if torch.any(counts.sum(dim=(1, 2, 3)) <= 0):
        raise ValueError("FIT window has no valid positive GT support")
    raw = torch.where(counts > 0, sums / counts.clamp_min(1), torch.zeros_like(sums))
    weighted_mean = ((raw * counts).sum(dim=(1, 2, 3), keepdim=True) /
                     counts.sum(dim=(1, 2, 3), keepdim=True))
    centered = torch.where(counts > 0, raw - weighted_mean, torch.zeros_like(raw))
    return PatchTargets(raw=raw, centered=centered, valid_counts=counts)


def shape_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    valid_counts: torch.Tensor,
) -> torch.Tensor:
    if predicted.shape != target.shape or target.shape != valid_counts.shape:
        raise ValueError("predicted residual, target, and valid counts must match")
    target = target.to(device=predicted.device, dtype=predicted.dtype)
    counts = valid_counts.to(device=predicted.device, dtype=predicted.dtype)
    denominator = counts.sum(dim=(1, 2, 3))
    if torch.any(denominator <= 0):
        raise ValueError("each training window needs positive GT support")
    support_mean = ((predicted * counts).sum(dim=(1, 2, 3)) / denominator).view(-1, 1, 1, 1)
    centered_prediction = predicted - support_mean
    difference = centered_prediction - target
    data_term = (difference.square() * counts).sum(dim=(1, 2, 3)) / denominator

    gradient_sum = torch.zeros_like(data_term)
    gradient_count = torch.zeros_like(data_term)
    horizontal_support = (counts[..., :, :-1] > 0) & (counts[..., :, 1:] > 0)
    if horizontal_support.numel():
        horizontal_error = torch.abs(
            (centered_prediction[..., :, 1:] - centered_prediction[..., :, :-1]) -
            (target[..., :, 1:] - target[..., :, :-1])
        )
        gradient_sum += (horizontal_error * horizontal_support).sum(dim=(1, 2, 3))
        gradient_count += horizontal_support.sum(dim=(1, 2, 3))
    vertical_support = (counts[..., :-1, :] > 0) & (counts[..., 1:, :] > 0)
    if vertical_support.numel():
        vertical_error = torch.abs(
            (centered_prediction[..., 1:, :] - centered_prediction[..., :-1, :]) -
            (target[..., 1:, :] - target[..., :-1, :])
        )
        gradient_sum += (vertical_error * vertical_support).sum(dim=(1, 2, 3))
        gradient_count += vertical_support.sum(dim=(1, 2, 3))
    gradient_term = torch.where(
        gradient_count > 0,
        gradient_sum / gradient_count.clamp_min(1),
        torch.zeros_like(gradient_sum),
    )
    return (data_term + 0.1 * gradient_term).mean()


def fit_channel_stats(windows: Sequence[torch.Tensor], groups: Sequence[str]) -> ChannelStats:
    if not windows or len(windows) != len(groups):
        raise ValueError("normalization needs matching FIT windows and groups")
    group_values: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for values, group in zip(windows, groups):
        if values.ndim != 4 or values.shape[1] != INPUT_CHANNELS:
            raise ValueError("normalization windows must be [V,105,Hp,Wp]")
        values = values.to(torch.float64)
        mean = values.mean(dim=(0, 2, 3))
        second = values.square().mean(dim=(0, 2, 3))
        group_values.setdefault(str(group), []).append((mean, second))
    group_means, group_seconds = [], []
    for group in sorted(group_values):
        group_means.append(torch.stack([item[0] for item in group_values[group]]).mean(dim=0))
        group_seconds.append(torch.stack([item[1] for item in group_values[group]]).mean(dim=0))
    mean = torch.stack(group_means).mean(dim=0)
    second = torch.stack(group_seconds).mean(dim=0)
    std = torch.sqrt(torch.clamp(second - mean.square(), min=0)).clamp_min(STD_FLOOR)
    return ChannelStats(
        mean=mean.to(torch.float32),
        std=std.to(torch.float32),
        fit_groups=tuple(sorted(group_values)),
        fit_windows=len(windows),
    )


class GroupBalancedSampler:
    def __init__(self, groups: Sequence[str], *, seed: int) -> None:
        if not groups:
            raise ValueError("sampler needs FIT windows")
        self._rng = np.random.default_rng(seed)
        self._indices: dict[str, np.ndarray] = {}
        for index, group in enumerate(groups):
            self._indices.setdefault(str(group), []).append(index)
        self._indices = {key: np.asarray(value, dtype=np.int64) for key, value in self._indices.items()}
        self._groups = tuple(sorted(self._indices))

    def sample(self, count: int) -> list[int]:
        selected = []
        for _ in range(count):
            group = self._groups[int(self._rng.integers(len(self._groups)))]
            cases = self._indices[group]
            selected.append(int(cases[int(self._rng.integers(len(cases)))]))
        return selected


def _stack_windows(windows: Sequence[PreparedWindow], indices: Sequence[int], device: torch.device):
    inputs = torch.stack([windows[index].inputs for index in indices]).to(device=device, dtype=torch.float32)
    targets = torch.stack([windows[index].target for index in indices]).to(device=device, dtype=torch.float32)
    counts = torch.stack([windows[index].valid_counts for index in indices]).to(
        device=device, dtype=torch.float32,
    )
    return inputs, targets, counts


@torch.no_grad()
def _mean_fit_loss(
    model: ShapeAdapter,
    windows: Sequence[PreparedWindow],
    stats: ChannelStats,
    device: torch.device,
) -> float:
    model.eval()
    losses = []
    for index in range(len(windows)):
        inputs, targets, counts = _stack_windows(windows, [index], device)
        losses.append(float(shape_loss(model(stats.normalize(inputs)), targets, counts).item()))
    model.train()
    return float(np.mean(losses))


def train_adapter(
    windows: Sequence[PreparedWindow],
    stats: ChannelStats,
    *,
    device: str | torch.device,
    steps: int,
    seed: int,
    log_interval: int = 250,
) -> tuple[ShapeAdapter, dict[str, Any]]:
    if steps <= 0:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    resolved_device = torch.device(device)
    model = ShapeAdapter().to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sampler = GroupBalancedSampler([window.group for window in windows], seed=seed)
    initial_loss = _mean_fit_loss(model, windows, stats, resolved_device)
    history = [{"step": 0, "fit_loss": initial_loss}]
    started = time.perf_counter()
    for step in range(1, steps + 1):
        indices = sampler.sample(4)
        inputs, targets, counts = _stack_windows(windows, indices, resolved_device)
        optimizer.zero_grad(set_to_none=True)
        loss = shape_loss(model(stats.normalize(inputs)), targets, counts)
        loss.backward()
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        if step % log_interval == 0 or step == steps:
            record = {
                "step": step,
                "batch_loss": float(loss.detach().item()),
                "gradient_norm_before_clip": gradient_norm,
            }
            history.append(record)
            print(
                f"[train {step}/{steps}] loss={record['batch_loss']:.8f} "
                f"grad={gradient_norm:.6f}",
                flush=True,
            )
    final_loss = _mean_fit_loss(model, windows, stats, resolved_device)
    return model, {
        "optimizer": "AdamW",
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "batch_windows": 4,
        "gradient_clip_norm": 1.0,
        "optimizer_updates": steps,
        "sampled_windows": steps * 4,
        "initial_fit_loss": initial_loss,
        "final_fit_loss": final_loss,
        "loss_history": history,
        "training_seconds": time.perf_counter() - started,
    }


def predict_depth(
    model: ShapeAdapter,
    patch_inputs: torch.Tensor,
    native: Prediction,
    stats: ChannelStats,
) -> Prediction:
    """Predict from observable patches/features/native output; supervision is absent."""
    depth = _batched_depth(native.depth_z)
    device = next(model.parameters()).device
    inputs = patch_inputs.to(device=device, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        patch_delta = model(stats.normalize(inputs))
        batch, views, height, width = depth.shape
        full = F.interpolate(
            patch_delta.reshape(batch * views, 1, patch_delta.shape[-2], patch_delta.shape[-1]),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).reshape(batch, views, height, width)
        full = full - full.mean(dim=(1, 2, 3), keepdim=True)
        corrected = depth.to(device=device, dtype=full.dtype) * torch.exp(full)
    return Prediction(
        depth_z=corrected.to(native.depth_z.device),
        c2w=native.c2w.clone(),
        confidence=native.confidence,
        pointmap=native.pointmap,
    )


def valid_neighbor_log_gradient_error(
    prediction: torch.Tensor,
    depth_z: np.ndarray,
    valid: np.ndarray,
) -> float | None:
    predicted = prediction.detach().cpu().numpy().astype(np.float64, copy=False)
    target = np.asarray(depth_z, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if predicted.ndim == target.ndim + 1 and predicted.shape[0] == 1:
        predicted = predicted[0]
    if predicted.shape != target.shape or mask.shape != target.shape:
        raise ValueError("prediction, GT, and valid mask shapes must match for gradient scoring")
    requested = mask & np.isfinite(target) & (target > 0)
    if np.any(requested & (~np.isfinite(predicted) | (predicted <= 0))):
        raise ValueError("prediction is invalid on gradient-score support")
    support = requested & np.isfinite(predicted) & (predicted > 0)
    log_prediction = np.zeros_like(predicted)
    log_target = np.zeros_like(target)
    log_prediction[support] = np.log(predicted[support])
    log_target[support] = np.log(target[support])
    errors = []
    horizontal = support[..., :, :-1] & support[..., :, 1:]
    if horizontal.any():
        difference = np.abs(
            (log_prediction[..., :, 1:] - log_prediction[..., :, :-1]) -
            (log_target[..., :, 1:] - log_target[..., :, :-1])
        )
        errors.append(difference[horizontal])
    vertical = support[..., :-1, :] & support[..., 1:, :]
    if vertical.any():
        difference = np.abs(
            (log_prediction[..., 1:, :] - log_prediction[..., :-1, :]) -
            (log_target[..., 1:, :] - log_target[..., :-1, :])
        )
        errors.append(difference[vertical])
    if not errors:
        return None
    return float(np.mean(np.concatenate(errors)))


def valid_neighbor_count(depth_z: np.ndarray, valid: np.ndarray) -> int:
    """Count horizontal and vertical GT neighbor pairs supporting the diagnostic."""
    target = np.asarray(depth_z, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if mask.shape != target.shape:
        raise ValueError("GT and valid mask shapes must match for gradient coverage")
    support = mask & np.isfinite(target) & (target > 0)
    horizontal = support[..., :, :-1] & support[..., :, 1:]
    vertical = support[..., :-1, :] & support[..., 1:, :]
    return int(horizontal.sum() + vertical.sum())


def partition_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict], list[dict]]:
    fit, dev = [], []
    for source in rows:
        row = dict(source)
        role = str(row.get("role", ""))
        if role == "TEST_NEW":
            raise ValueError("TEST_NEW rows are forbidden in the shape probe")
        if role == "FIT":
            fit.append(row)
        elif role == "DEV":
            dev.append(row)
        elif role != "CAL":
            raise ValueError(f"unsupported shape-probe role: {role!r}")
    if not fit or not dev:
        raise ValueError("shape probe requires FIT and DEV rows")
    return fit, dev


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping) or not isinstance(document.get("rows"), list):
        raise ValueError("feature manifest must be an object containing rows")
    if not all(isinstance(row, Mapping) for row in document["rows"]):
        raise ValueError("feature manifest rows must be objects")
    return [dict(row) for row in document["rows"]]


def _load_semantic(row: Mapping[str, Any]) -> torch.Tensor:
    path = Path(str(row["feature_cache"]))
    if not path.is_absolute():
        raise ValueError("feature_cache paths must be absolute")
    with np.load(path, allow_pickle=False) as saved:
        missing = {"patch_projected", "cls", "patch_mean"} - set(saved.files)
        if missing:
            raise ValueError(f"feature cache {path} is missing {sorted(missing)}")
        projected = saved["patch_projected"].copy()
    return torch.from_numpy(projected)


def _prepare_fit_window(
    row: Mapping[str, Any],
    root: Path,
    *,
    arm: str,
    seed: int,
) -> PreparedWindow:
    observation, supervision = load_case(row, root)
    native = _load_native(row, root)
    inputs = assemble_patch_inputs(
        observation, native, _load_semantic(row), arm=arm, seed=seed,
    )
    targets = compute_patch_targets(supervision.depth_z, supervision.valid, native.depth_z)
    if inputs.shape[0] != 1 or targets.centered.shape[0] != 1:
        raise ValueError("shape probe expects one window per manifest row")
    if inputs.shape[-2:] != targets.centered.shape[-2:]:
        raise ValueError("feature and target patch grids differ")
    return PreparedWindow(
        inputs=inputs[0].cpu(),
        target=targets.centered[0].to(torch.float32),
        valid_counts=targets.valid_counts[0].to(torch.float32),
        case_id=str(row["id"]),
        group=str(row["group"]),
    )


def _score_methods(native: Prediction, learned: Prediction, supervision) -> dict[str, Any]:
    result = {}
    for name, prediction in (("native", native), ("arm", learned)):
        scores = score_prediction(prediction, supervision)
        scores["valid_neighbor_log_gradient_mae"] = valid_neighbor_log_gradient_error(
            prediction.depth_z, supervision.depth_z, supervision.valid,
        )
        result[name] = scores
    return result


def _mean_numeric(records: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, float | None]:
    result = {}
    for key in keys:
        values = [float(record[key]) for record in records
                  if record.get(key) is not None and np.isfinite(record[key])]
        result[key] = float(np.mean(values)) if values else None
    return result


def _summarize_group(cases: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    gradient_values = [
        case["scores"][method]["valid_neighbor_log_gradient_mae"] for case in cases
        if case["scores"][method]["valid_neighbor_log_gradient_mae"] is not None
    ]
    return {
        "raw": _mean_numeric([case["scores"][method]["raw"] for case in cases], SCORE_METRICS),
        "one_window_aligned": _mean_numeric(
            [case["scores"][method]["one_window_aligned"] for case in cases], SCORE_METRICS,
        ),
        "valid_neighbor_log_gradient_mae": (
            float(np.mean(gradient_values)) if gradient_values else None
        ),
        "valid_neighbor_log_gradient_mae_coverage": {
            "eligible_cases": len(gradient_values),
            "total_cases": len(cases),
            "valid_neighbor_count": sum(
                int(case["gradient_diagnostic"]["valid_neighbor_count"]) for case in cases
            ),
        },
    }


def _gradient_coverage(cases: Sequence[Mapping[str, Any]]) -> dict[str, int | float]:
    total_cases = len(cases)
    eligible_cases = sum(bool(case["gradient_diagnostic"]["applicable"]) for case in cases)
    groups = {str(case["group_id"]) for case in cases}
    eligible_groups = {
        str(case["group_id"]) for case in cases if case["gradient_diagnostic"]["applicable"]
    }
    total_groups = len(groups)
    return {
        "eligible_cases": eligible_cases,
        "total_cases": total_cases,
        "eligible_case_fraction": eligible_cases / total_cases if total_cases else 0.0,
        "eligible_groups": len(eligible_groups),
        "total_groups": total_groups,
        "eligible_group_fraction": len(eligible_groups) / total_groups if total_groups else 0.0,
        "valid_neighbor_count": sum(
            int(case["gradient_diagnostic"]["valid_neighbor_count"]) for case in cases
        ),
    }


def _group_summaries(cases: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for case in cases:
        grouped.setdefault(str(case["group_id"]), []).append(case)
    per_group = {
        group: {method: _summarize_group(records, method) for method in ("native", "arm")}
        for group, records in sorted(grouped.items())
    }
    equal_group = {}
    gradient_coverage = _gradient_coverage(cases)
    for method in ("native", "arm"):
        gradient_groups = [
            summary[method]["valid_neighbor_log_gradient_mae"]
            for summary in per_group.values()
            if summary[method]["valid_neighbor_log_gradient_mae"] is not None
        ]
        equal_group[method] = {
            "raw": _mean_numeric(
                [summary[method]["raw"] for summary in per_group.values()], SCORE_METRICS,
            ),
            "one_window_aligned": _mean_numeric(
                [summary[method]["one_window_aligned"] for summary in per_group.values()],
                SCORE_METRICS,
            ),
            "valid_neighbor_log_gradient_mae": (
                float(np.mean(gradient_groups)) if gradient_groups else None
            ),
            "valid_neighbor_log_gradient_mae_coverage": dict(gradient_coverage),
        }
    return per_group, equal_group


def _paired_deltas(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    per_group, _ = _group_summaries(cases)
    result = {}
    for score_name in ("raw", "one_window_aligned"):
        result[score_name] = {}
        for metric in SCORE_METRICS:
            deltas = []
            for summary in per_group.values():
                learned = summary["arm"][score_name][metric]
                native = summary["native"][score_name][metric]
                if learned is not None and native is not None:
                    deltas.append(learned - native)
            result[score_name][metric] = float(np.mean(deltas)) if deltas else None
    gradient_deltas = [
        summary["arm"]["valid_neighbor_log_gradient_mae"] -
        summary["native"]["valid_neighbor_log_gradient_mae"]
        for summary in per_group.values()
        if summary["arm"]["valid_neighbor_log_gradient_mae"] is not None
        and summary["native"]["valid_neighbor_log_gradient_mae"] is not None
    ]
    result["valid_neighbor_log_gradient_mae"] = (
        float(np.mean(gradient_deltas)) if gradient_deltas else None
    )
    result["valid_neighbor_log_gradient_mae_coverage"] = _gradient_coverage(cases)
    return result


def run_probe(
    rows: Sequence[Mapping[str, Any]],
    *,
    root: str | Path,
    output: str | Path,
    device: str,
    steps: int,
    seed: int,
    arm: str,
) -> dict[str, Any]:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    rows = [dict(row) for row in rows]
    fit_rows, dev_rows = partition_rows(rows)
    validate_roles(rows)
    root_path = Path(root)
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    fit_windows = []
    for position, row in enumerate(fit_rows, start=1):
        print(f"[prepare {position}/{len(fit_rows)}] FIT {row['id']}", flush=True)
        fit_windows.append(_prepare_fit_window(row, root_path, arm=arm, seed=seed))
    stats = fit_channel_stats(
        [window.inputs for window in fit_windows], [window.group for window in fit_windows],
    )
    model, training = train_adapter(
        fit_windows, stats, device=device, steps=steps, seed=seed,
    )

    cases = []
    observed_shapes = {tuple(window.inputs.shape) for window in fit_windows}
    for position, row in enumerate(dev_rows, start=1):
        print(f"[evaluate {position}/{len(dev_rows)}] DEV {row['id']}", flush=True)
        observation, supervision = load_case(row, root_path)
        native = _load_native(row, root_path)
        inputs = assemble_patch_inputs(
            observation, native, _load_semantic(row), arm=arm, seed=seed,
        )
        observed_shapes.add(tuple(inputs.shape[1:]))
        learned = predict_depth(model, inputs, native, stats)
        neighbor_count = valid_neighbor_count(supervision.depth_z, supervision.valid)
        cases.append({
            "case_id": str(row["id"]),
            "group_id": str(row["group"]),
            "gradient_diagnostic": {
                "applicable": neighbor_count > 0,
                "valid_neighbor_count": neighbor_count,
            },
            "scores": _score_methods(native, learned, supervision),
        })
    per_group, equal_group = _group_summaries(cases)
    paired = _paired_deltas(cases)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    checkpoint = {
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "channel_mean": stats.mean.cpu(),
        "channel_std": stats.std.cpu(),
        "fit_groups": stats.fit_groups,
        "fit_windows": stats.fit_windows,
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "training": training,
    }
    torch.save(checkpoint, output_path / "checkpoint.final.pt")
    per_case_payload = {
        "scorer": "geometry64-score-v1",
        "alignment_diagnostic": "one scale per complete window",
        "gradient_metric": (
            "sparse-GT diagnostic only, not primary; valid-neighbor mean absolute "
            "log-depth-gradient error, null when a case has no valid neighbor pair"
        ),
        "cases": cases,
    }
    (output_path / "per_case_scores.json").write_text(
        json.dumps(per_case_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    report = {
        "status": "complete",
        "scope": "FIT-trained old-DEV exploratory shape probe; not a fresh external test",
        "arm": arm,
        "controls": ["native", arm],
        "fit_rows": len(fit_rows),
        "dev_rows": len(dev_rows),
        "excluded_cal_rows": sum(row["role"] == "CAL" for row in rows),
        "fit_groups": sorted({str(row["group"]) for row in fit_rows}),
        "dev_groups": sorted({str(row["group"]) for row in dev_rows}),
        "preprocessing": {
            "patch_pool": "avg_pool2d kernel=14 stride=14",
            "observable_channels": list(OBSERVABLE_NAMES),
            "semantic_channels": FEATURE_CHANNELS,
            "input_channels": INPUT_CHANNELS,
            "normalization": "FIT-only equal-group then equal-window channel moments",
            "window_centering": "all views and spatial patches jointly",
            "full_resolution_upsample": "bilinear align_corners=False then recenter window mean",
            "rgb_patch_control": (
                "architecture-matched 96-channel fixed seed Gaussian projection; "
                "not feature-distribution matched"
            ),
            "shuffled_control": "seeded per-view spatial permutation; nine observables unchanged",
            "gt_used_by_prediction": False,
            "gt_scale_applied_by_prediction": False,
            "native_c2w_unchanged": True,
        },
        "model": {
            "architecture": "Conv1x1(105,64)-GELU-Conv3x3(64,32)-GELU-Conv1x1(32,1)",
            "parameter_count": parameter_count,
            "delta_formula": "0.175*(tanh(raw)-window_mean(tanh(raw)))",
            "absolute_patch_delta_bound": 0.35,
            "last_layer_zero_initialized": True,
            "input_shapes": [list(shape) for shape in sorted(observed_shapes)],
        },
        "training": training,
        "steps": steps,
        "seed": seed,
        "device": str(device),
        "cost": {
            "optimizer_updates": training["optimizer_updates"],
            "sampled_fit_windows": training["sampled_windows"],
            "training_seconds": training["training_seconds"],
            "total_seconds": time.perf_counter() - started,
        },
        "per_group_means": per_group,
        "equal_group_means": equal_group,
        "paired_equal_group_delta_arm_minus_native": paired,
        "gradient_diagnostic_note": (
            "Sparse-GT diagnostic only, not a primary metric; null for cases and groups "
            "without a valid horizontal or vertical neighbor pair."
        ),
        "gradient_diagnostic_coverage": _gradient_coverage(cases),
        "per_case_scores": "per_case_scores.json",
        "checkpoint": "checkpoint.final.pt",
    }
    (output_path / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arm", choices=ARMS, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = _read_manifest(Path(args.feature_manifest))
    run_probe(
        rows,
        root=args.root,
        output=args.output,
        device=args.device,
        steps=args.steps,
        seed=args.seed,
        arm=args.arm,
    )
    return 0


__all__ = [
    "ARMS", "ChannelStats", "GroupBalancedSampler", "PatchTargets", "PreparedWindow",
    "ShapeAdapter", "assemble_patch_inputs", "bounded_delta", "build_parser",
    "compute_patch_targets", "extract_observable_patches", "fit_channel_stats", "main",
    "partition_rows", "predict_depth", "project_rgb_patches", "run_probe", "shape_loss",
    "train_adapter", "valid_neighbor_log_gradient_error",
]


if __name__ == "__main__":
    raise SystemExit(main())
