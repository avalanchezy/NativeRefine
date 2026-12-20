"""Frozen RGB correspondence test-time geometry refinement probe."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from round2.data.adapters import load_case
from round2.data.contracts import Prediction
from scale_probe import SCORE_METRICS, _load_native, score_prediction
from semantic_cache import select_rows
from shape_probe import valid_neighbor_count, valid_neighbor_log_gradient_error


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
GGPT_REFERENCE = Path(os.environ.get("CORRESPONDENCE_GGPT_REFERENCE", PACKAGE_ROOT / "external" / "GGPT"))
ROMAV2_CHECKPOINT = Path(os.environ.get("CORRESPONDENCE_ROMA_CHECKPOINT", PACKAGE_ROOT / "external" / "weights" / "romav2.pt"))
SUPERPOINT_CHECKPOINT = Path(os.environ.get("CORRESPONDENCE_SUPERPOINT_CHECKPOINT", PACKAGE_ROOT / "external" / "weights" / "superpoint_v1.pth"))
ARMS = ("native", "no_correspondence", "depth_only", "joint", "shuffled_joint")
CORRESPONDENCE_ARMS = ("depth_only", "joint", "shuffled_joint")
PATCH_SIZE = 14
MIN_MATCHES = 16
MAX_MATCHES_PER_DIRECTION = 1024
OPTIMIZER_LR = 0.03
DEFAULT_STEPS = 80


@dataclass(frozen=True)
class MatchSet:
    source_index: torch.Tensor
    target_index: torch.Tensor
    source_uv: torch.Tensor
    target_uv: torch.Tensor
    overlap: torch.Tensor
    cycle_error: torch.Tensor

    def __post_init__(self) -> None:
        count = len(self.source_index)
        if any(len(value) != count for value in (
            self.target_index, self.source_uv, self.target_uv, self.overlap, self.cycle_error,
        )):
            raise ValueError("match fields must have equal lengths")
        if self.source_uv.shape != (count, 2) or self.target_uv.shape != (count, 2):
            raise ValueError("match coordinates must be [N,2]")

    def __len__(self) -> int:
        return len(self.source_index)

    @classmethod
    def empty(cls) -> "MatchSet":
        return cls(
            source_index=torch.empty(0, dtype=torch.long),
            target_index=torch.empty(0, dtype=torch.long),
            source_uv=torch.empty(0, 2, dtype=torch.float32),
            target_uv=torch.empty(0, 2, dtype=torch.float32),
            overlap=torch.empty(0, dtype=torch.float32),
            cycle_error=torch.empty(0, dtype=torch.float32),
        )

    def to(self, device: str | torch.device) -> "MatchSet":
        return MatchSet(*(
            value.to(device) for value in (
                self.source_index, self.target_index, self.source_uv,
                self.target_uv, self.overlap, self.cycle_error,
            )
        ))

    def numpy_dict(self) -> dict[str, np.ndarray]:
        return {
            "source_index": self.source_index.cpu().numpy(),
            "target_index": self.target_index.cpu().numpy(),
            "source_uv": self.source_uv.cpu().numpy(),
            "target_uv": self.target_uv.cpu().numpy(),
            "overlap": self.overlap.cpu().numpy(),
            "cycle_error": self.cycle_error.cpu().numpy(),
        }


@dataclass(frozen=True)
class OptimizationResult:
    depth_z: torch.Tensor
    c2w: torch.Tensor
    status: str
    reason: str | None
    steps_completed: int
    reprojection_before: float | None
    reprojection_after: float | None
    final_loss: float | None
    elapsed_seconds: float


def normalized_warp_to_pixels(warp: torch.Tensor, *, height: int, width: int) -> torch.Tensor:
    pixels = (warp + 1.0) / 2.0
    result = pixels.clone()
    result[..., 0] = result[..., 0] * width - 0.5
    result[..., 1] = result[..., 1] * height - 0.5
    return result


def verify_direction_indexing(
    raw_ab: torch.Tensor,
    raw_ba: torch.Tensor,
    dense_matches: torch.Tensor,
    *,
    height: int,
    width: int,
) -> dict[str, float]:
    expected = {}
    for name, raw in (("warp_AB", raw_ab), ("warp_BA", raw_ba)):
        resized = F.interpolate(
            raw.permute(0, 3, 1, 2),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).permute(0, 2, 3, 1)
        expected[name] = normalized_warp_to_pixels(resized, height=height, width=width)[0]
    dense = dense_matches.reshape(2, 2, height, width, 2)
    errors = {
        "warp_AB": float((dense[1, 0] - expected["warp_AB"]).abs().max().item()),
        "warp_BA": float((dense[0, 1] - expected["warp_BA"]).abs().max().item()),
    }
    if any(value != 0.0 for value in errors.values()):
        raise ValueError(f"RoMa direction conversion mismatch: {errors}")
    return errors


def _select_evenly(indices: torch.Tensor, maximum: int) -> torch.Tensor:
    if len(indices) <= maximum:
        return indices
    positions = np.rint(np.linspace(0, len(indices) - 1, maximum)).astype(np.int64)
    return indices[torch.from_numpy(positions).to(indices.device)]


def _one_direction(
    outputs: Mapping[str, torch.Tensor],
    *,
    local_source: int,
    local_target: int,
    global_source: int,
    global_target: int,
    height: int,
    width: int,
) -> MatchSet:
    y, x = torch.meshgrid(
        torch.arange(4, height, 8),
        torch.arange(4, width, 8),
        indexing="ij",
    )
    source_uv = torch.stack((x.reshape(-1), y.reshape(-1)), dim=1).float()
    pixel_ids = (source_uv[:, 1].long() * width + source_uv[:, 0].long())
    output_device = outputs["pred_matches_lr"].device
    pixel_ids_device = pixel_ids.to(output_device)
    target_uv = outputs["pred_matches_lr"][local_target, local_source, pixel_ids_device].detach().cpu().float()
    overlap = outputs["pred_scores"][local_target, local_source, pixel_ids_device].detach().cpu().float()
    cycle = outputs["pred_cycle_error"][local_target, local_source, pixel_ids_device].detach().cpu().float()
    eligible = (
        torch.isfinite(target_uv).all(dim=1) & torch.isfinite(overlap) & torch.isfinite(cycle) &
        (target_uv[:, 0] >= 0) & (target_uv[:, 0] <= width - 1) &
        (target_uv[:, 1] >= 0) & (target_uv[:, 1] <= height - 1) &
        (overlap >= 0.5) & (cycle <= 1.5)
    )
    chosen = _select_evenly(torch.nonzero(eligible, as_tuple=False).flatten(), MAX_MATCHES_PER_DIRECTION)
    count = len(chosen)
    return MatchSet(
        source_index=torch.full((count,), global_source, dtype=torch.long),
        target_index=torch.full((count,), global_target, dtype=torch.long),
        source_uv=source_uv[chosen],
        target_uv=target_uv[chosen],
        overlap=overlap[chosen],
        cycle_error=cycle[chosen],
    )


def concatenate_matches(parts: Sequence[MatchSet]) -> MatchSet:
    if not parts:
        return MatchSet.empty()
    return MatchSet(*(
        torch.cat([getattr(part, name) for part in parts], dim=0)
        for name in (
            "source_index", "target_index", "source_uv", "target_uv", "overlap", "cycle_error",
        )
    ))


def compact_pair_matches(
    outputs: Mapping[str, torch.Tensor],
    *,
    global_source: int,
    global_target: int,
    height: int,
    width: int,
) -> MatchSet:
    required = {"pred_matches_lr", "pred_scores", "pred_cycle_error"}
    if required - set(outputs):
        raise ValueError(f"matcher output is missing {sorted(required - set(outputs))}")
    forward = _one_direction(
        outputs,
        local_source=0,
        local_target=1,
        global_source=global_source,
        global_target=global_target,
        height=height,
        width=width,
    )
    backward = _one_direction(
        outputs,
        local_source=1,
        local_target=0,
        global_source=global_target,
        global_target=global_source,
        height=height,
        width=width,
    )
    return concatenate_matches((forward, backward))


def shuffle_match_targets(matches: MatchSet, *, seed: int) -> MatchSet:
    shuffled = matches.target_uv.clone()
    rng = np.random.default_rng(seed)
    pairs = sorted(set(zip(matches.source_index.tolist(), matches.target_index.tolist())))
    for source, target in pairs:
        members = torch.nonzero(
            (matches.source_index == source) & (matches.target_index == target), as_tuple=False,
        ).flatten()
        permutation = torch.from_numpy(rng.permutation(len(members))).to(members.device)
        shuffled[members] = matches.target_uv[members[permutation]]
    return MatchSet(
        matches.source_index.clone(), matches.target_index.clone(), matches.source_uv.clone(),
        shuffled, matches.overlap.clone(), matches.cycle_error.clone(),
    )


def _batched_depth(value: torch.Tensor) -> torch.Tensor:
    return value[None] if value.ndim == 3 else value


def _batched_poses(value: torch.Tensor) -> torch.Tensor:
    return value[None] if value.ndim == 3 else value


def _view_intrinsics(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 4 and value.shape[0] == 1:
        return value[0]
    return value


def target_camera_points(
    depth_z: torch.Tensor,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    matches: MatchSet,
) -> torch.Tensor:
    depth = _batched_depth(depth_z)
    poses = _batched_poses(c2w)
    k = _view_intrinsics(intrinsics).to(device=depth.device, dtype=depth.dtype)
    match = matches.to(depth.device)
    if depth.shape[0] != 1 or poses.shape[0] != 1:
        raise ValueError("correspondence optimizer accepts one window at a time")
    if len(match) == 0:
        return torch.empty(0, 3, device=depth.device, dtype=depth.dtype)
    source = match.source_index.long()
    target = match.target_index.long()
    x = match.source_uv[:, 0].long()
    y = match.source_uv[:, 1].long()
    source_depth = depth[0, source, y, x]
    homogeneous = torch.cat((match.source_uv.to(depth.dtype), torch.ones(len(match), 1, device=depth.device)), dim=1)
    rays = torch.linalg.solve(k[source], homogeneous.unsqueeze(-1)).squeeze(-1)
    point_source = rays * source_depth[:, None]
    source_to_target = torch.linalg.inv(poses[0, target]) @ poses[0, source]
    return (
        source_to_target[:, :3, :3] @ point_source.unsqueeze(-1)
    ).squeeze(-1) + source_to_target[:, :3, 3]


def reproject_matches(
    depth_z: torch.Tensor,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    matches: MatchSet,
) -> tuple[torch.Tensor, torch.Tensor]:
    point_target = target_camera_points(depth_z, c2w, intrinsics, matches)
    k = _view_intrinsics(intrinsics).to(device=point_target.device, dtype=point_target.dtype)
    target = matches.target_index.to(point_target.device)
    projected_homogeneous = (k[target] @ point_target.unsqueeze(-1)).squeeze(-1)
    z = point_target[:, 2]
    safe_z = torch.where(z >= 0, z.clamp_min(1e-6), z.clamp_max(-1e-6))
    return projected_homogeneous[:, :2] / safe_z[:, None], z


def bearing_residuals(
    point_target: torch.Tensor,
    target_intrinsics: torch.Tensor,
    target_uv: torch.Tensor,
    *,
    height: int,
    width: int,
) -> torch.Tensor:
    """Signed chordal residual calibrated to normalized pixels at the fixed target.

    The radial component is second order near agreement, but nonzero at the
    antipode. Only the fixed target projection enters a Z denominator.
    """
    homogeneous = torch.cat((target_uv, torch.ones_like(target_uv[:, :1])), dim=1)
    bstar = F.normalize(torch.linalg.solve(target_intrinsics, homogeneous.unsqueeze(-1)).squeeze(-1), dim=1)
    bearing = F.normalize(point_target, dim=1)
    difference = bearing - bstar
    target_h = (target_intrinsics @ bstar.unsqueeze(-1)).squeeze(-1)
    jacobian = (
        target_intrinsics[:, :2, :] * target_h[:, 2, None, None]
        - target_h[:, :2, None] * target_intrinsics[:, 2:3, :]
    ) / target_h[:, 2, None, None].square() / max(height, width)
    tangent = (jacobian @ difference.unsqueeze(-1)).squeeze(-1)
    scale = torch.sqrt(target_intrinsics[:, 0, 0] * target_intrinsics[:, 1, 1]) / max(height, width)
    radial = scale * (bstar * difference).sum(dim=1)
    return torch.cat((tangent, radial[:, None]), dim=1)


def _se3_generator(omega: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    generator = torch.zeros(*omega.shape[:-1], 4, 4, device=omega.device, dtype=omega.dtype)
    wx, wy, wz = omega.unbind(dim=-1)
    generator[..., 0, 1] = -wz
    generator[..., 0, 2] = wy
    generator[..., 1, 0] = wz
    generator[..., 1, 2] = -wx
    generator[..., 2, 0] = -wy
    generator[..., 2, 1] = wx
    generator[..., :3, 3] = translation
    return generator


def apply_pose_correction(
    native_c2w: torch.Tensor,
    pose_raw: torch.Tensor,
    *,
    median_depth: float | torch.Tensor,
) -> torch.Tensor:
    poses = _batched_poses(native_c2w)
    if pose_raw.shape != (poses.shape[1] - 1, 6):
        raise ValueError("pose_raw must contain one 6D correction for every non-first view")
    bounded = torch.tanh(pose_raw)
    omega = 0.05 * bounded[:, :3]
    scale = torch.as_tensor(median_depth, device=poses.device, dtype=poses.dtype)
    translation = 0.02 * scale * bounded[:, 3:]
    update = torch.matrix_exp(_se3_generator(omega, translation))
    corrected = poses.clone()
    corrected[:, 1:] = poses[:, 1:] @ update.unsqueeze(0)
    return corrected


def apply_depth_correction(
    native_depth: torch.Tensor,
    depth_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    depth = _batched_depth(native_depth)
    squashed = torch.tanh(depth_raw)
    coarse_delta = 0.175 * (squashed - squashed.mean(dim=(1, 2, 3), keepdim=True))
    batch, views, height, width = depth.shape
    full_delta = F.interpolate(
        coarse_delta.reshape(batch * views, 1, *coarse_delta.shape[-2:]),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).reshape(batch, views, height, width)
    full_delta = full_delta - full_delta.mean(dim=(1, 2, 3), keepdim=True)
    return depth * torch.exp(full_delta), coarse_delta, full_delta


def correspondence_objective(
    depth_z: torch.Tensor,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    matches: MatchSet,
    *,
    median_depth: torch.Tensor,
    objective_kind: str = "pixel",
) -> tuple[torch.Tensor, dict[str, Any]]:
    height, width = depth_z.shape[-2:]
    if objective_kind == "pixel":
        projected, target_z = reproject_matches(depth_z, c2w, intrinsics, matches)
        target = matches.target_uv.to(device=projected.device, dtype=projected.dtype)
        coordinate_loss = F.huber_loss(
            projected / max(height, width), target / max(height, width),
            delta=0.005, reduction="none",
        ).sum(dim=1)
    elif objective_kind == "bearing":
        points = target_camera_points(depth_z, c2w, intrinsics, matches)
        fixed = matches.to(points.device)
        k = _view_intrinsics(intrinsics).to(device=points.device, dtype=points.dtype)
        residual = bearing_residuals(
            points, k[fixed.target_index], fixed.target_uv.to(points.dtype), height=height, width=width,
        )
        target_z = points[:, 2]
        coordinate_loss = F.huber_loss(residual, torch.zeros_like(residual), delta=0.005, reduction="none").sum(dim=1)
    else:
        raise ValueError("objective_kind must be pixel or bearing")
    weight = matches.overlap.to(device=coordinate_loss.device, dtype=coordinate_loss.dtype)
    reprojection = (coordinate_loss * weight).sum() / weight.sum().clamp_min(1e-8)
    cheirality = torch.relu(1e-4 - target_z / median_depth).square().mean()
    return reprojection + cheirality, {
        "match_count": len(matches),
        "reprojection_loss": reprojection,
        "cheirality_penalty": cheirality,
    }


@torch.no_grad()
def bearing_diagnostic(depth_z, c2w, intrinsics, matches: MatchSet) -> dict[str, float | None]:
    if not len(matches):
        return {"angular_degrees": None, "calibrated_chordal_norm": None}
    points = target_camera_points(depth_z, c2w, intrinsics, matches)
    fixed = matches.to(points.device)
    k = _view_intrinsics(intrinsics).to(device=points.device, dtype=points.dtype)[fixed.target_index]
    uv = fixed.target_uv.to(points.dtype)
    target = F.normalize(torch.linalg.solve(k, torch.cat((uv, torch.ones_like(uv[:, :1])), dim=1).unsqueeze(-1)).squeeze(-1), dim=1)
    predicted = F.normalize(points, dim=1)
    # atan2 avoids acos precision loss close to zero angular error.
    angle = torch.atan2(torch.linalg.vector_norm(torch.cross(predicted, target, dim=1), dim=1), (predicted * target).sum(dim=1))
    residual = bearing_residuals(points, k, uv, height=depth_z.shape[-2], width=depth_z.shape[-1])
    weight = fixed.overlap.to(points.dtype)
    return {
        "angular_degrees": float(((torch.rad2deg(angle) * weight).sum() / weight.sum()).item()),
        "calibrated_chordal_norm": float(((torch.linalg.vector_norm(residual, dim=1) * weight).sum() / weight.sum()).item()),
    }


def _coarse_gradient_prior(delta: torch.Tensor) -> torch.Tensor:
    terms = []
    if delta.shape[-1] > 1:
        terms.append((delta[..., 1:] - delta[..., :-1]).square().mean())
    if delta.shape[-2] > 1:
        terms.append((delta[..., 1:, :] - delta[..., :-1, :]).square().mean())
    return torch.stack(terms).mean() if terms else delta.new_zeros(())


@torch.no_grad()
def reprojection_error_pixels(
    depth_z: torch.Tensor,
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    matches: MatchSet,
) -> float | None:
    if len(matches) == 0:
        return None
    projected, _ = reproject_matches(depth_z, c2w, intrinsics, matches)
    target = matches.target_uv.to(projected.device)
    weight = matches.overlap.to(projected.device)
    error = torch.linalg.norm(projected - target, dim=1)
    return float(((error * weight).sum() / weight.sum()).item())


def _fallback(
    depth: torch.Tensor,
    c2w: torch.Tensor,
    reason: str,
    *,
    started: float,
    reprojection_before: float | None = None,
    steps_completed: int = 0,
) -> OptimizationResult:
    return OptimizationResult(
        depth_z=depth.clone(), c2w=c2w.clone(), status="fallback", reason=reason,
        steps_completed=steps_completed,
        reprojection_before=reprojection_before,
        reprojection_after=reprojection_before,
        final_loss=None, elapsed_seconds=time.perf_counter() - started,
    )


def optimize_geometry(
    native_depth: torch.Tensor,
    native_c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    rgb: torch.Tensor,
    matches: MatchSet,
    arm: str,
    device: str | torch.device,
    steps: int = DEFAULT_STEPS,
    seed: int = 42,
    objective_kind: str = "pixel",
) -> OptimizationResult:
    """Optimize only native geometry from RGB-derived fixed correspondences."""
    del seed
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if objective_kind not in ("pixel", "bearing"):
        raise ValueError("objective_kind must be pixel or bearing")
    started = time.perf_counter()
    depth_input = _batched_depth(native_depth)
    pose_input = _batched_poses(native_c2w)
    if arm == "native":
        return OptimizationResult(
            depth_input.clone(), pose_input.clone(), "native", None, 0, None, None, None,
            time.perf_counter() - started,
        )
    resolved = torch.device(device)
    depth = depth_input.to(resolved, dtype=torch.float32)
    poses = pose_input.to(resolved, dtype=torch.float32)
    k = _view_intrinsics(intrinsics).to(resolved, dtype=torch.float32)
    images = rgb.to(resolved, dtype=torch.float32)
    if images.ndim != 4 or images.shape[0] != depth.shape[1] or images.shape[-2:] != depth.shape[-2:]:
        raise ValueError("RGB must be [V,3,H,W] at native depth resolution")
    if torch.any(~torch.isfinite(depth)) or torch.any(depth <= 0):
        raise ValueError("native depth must be finite and positive")
    fixed_matches = shuffle_match_targets(matches, seed=42) if arm == "shuffled_joint" else matches
    fixed_matches = fixed_matches.to(resolved)
    before = reprojection_error_pixels(depth, poses, k, fixed_matches)
    if arm in CORRESPONDENCE_ARMS and len(matches) < MIN_MATCHES:
        return _fallback(
            depth_input, pose_input, "low_match", started=started,
            reprojection_before=before,
        )
    median_depth = depth.median().detach()
    patch_height, patch_width = depth.shape[-2] // PATCH_SIZE, depth.shape[-1] // PATCH_SIZE
    depth_raw = torch.zeros(
        1, depth.shape[1], patch_height, patch_width, device=resolved, requires_grad=True,
    )
    optimize_pose = arm in ("no_correspondence", "joint", "shuffled_joint")
    pose_raw = torch.zeros(depth.shape[1] - 1, 6, device=resolved, requires_grad=optimize_pose)
    parameters = [depth_raw] + ([pose_raw] if optimize_pose else [])
    optimizer = torch.optim.Adam(parameters, lr=OPTIMIZER_LR)
    final_loss = None
    completed = 0
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        corrected_depth, coarse_delta, _ = apply_depth_correction(depth, depth_raw)
        corrected_pose = (
            apply_pose_correction(poses, pose_raw, median_depth=median_depth)
            if optimize_pose else poses
        )
        prior = 0.01 * coarse_delta.square().mean() + 0.01 * _coarse_gradient_prior(coarse_delta)
        if optimize_pose:
            prior = prior + 0.001 * torch.tanh(pose_raw).square().mean()
        if arm == "no_correspondence":
            loss = prior
        else:
            match_loss, _ = correspondence_objective(
                corrected_depth, corrected_pose, k, fixed_matches, median_depth=median_depth,
                objective_kind=objective_kind,
            )
            loss = match_loss + prior
        if not torch.isfinite(loss):
            return _fallback(
                depth_input, pose_input, "numerical_nonfinite", started=started,
                reprojection_before=before, steps_completed=completed,
            )
        loss.backward()
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
            return _fallback(
                depth_input, pose_input, "numerical_nonfinite", started=started,
                reprojection_before=before, steps_completed=completed,
            )
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in parameters):
            return _fallback(
                depth_input, pose_input, "numerical_nonfinite", started=started,
                reprojection_before=before, steps_completed=completed + 1,
            )
        completed = step + 1
        final_loss = float(loss.detach().item())
    corrected_depth, _, _ = apply_depth_correction(depth, depth_raw)
    corrected_pose = (
        apply_pose_correction(poses, pose_raw, median_depth=median_depth)
        if optimize_pose else poses
    )
    after = reprojection_error_pixels(corrected_depth, corrected_pose, k, fixed_matches)
    return OptimizationResult(
        depth_z=corrected_depth.detach().to(native_depth.device, dtype=native_depth.dtype),
        c2w=corrected_pose.detach().to(native_c2w.device, dtype=native_c2w.dtype),
        status="complete",
        reason=None,
        steps_completed=completed,
        reprojection_before=before,
        reprojection_after=after,
        final_loss=final_loss,
        elapsed_seconds=time.perf_counter() - started,
    )


@contextmanager
def _reference_context(reference: Path):
    previous = Path.cwd()
    value = str(reference)
    inserted = value not in sys.path
    if inserted:
        sys.path.insert(0, value)
    os.chdir(reference)
    try:
        yield
    finally:
        os.chdir(previous)
        if inserted:
            sys.path.remove(value)


def match_window(
    models: Mapping[str, Any],
    images: torch.Tensor,
    match_images,
    *,
    capture_directions: bool,
) -> tuple[MatchSet, dict[str, Any]]:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("matcher RGB must be [V,3,H,W]")
    views, _, height, width = images.shape
    identity = torch.eye(3, device=images.device, dtype=torch.float32)
    parts = []
    direction_errors = None
    pair_calls = 0
    for source in range(views - 1):
        pair = images[source:source + 2]
        captured = {}
        model = models["romav2-base"]
        original_match = model.match
        if capture_directions and source == 0:
            def capture(*args, **kwargs):
                value = original_match(*args, **kwargs)
                captured.update({key: value[key] for key in ("warp_AB", "warp_BA")})
                return value
            model.match = capture
        try:
            with torch.no_grad():
                outputs = match_images(models, pair, height, width, identity)
        finally:
            if capture_directions and source == 0:
                model.match = original_match
        pair_calls += 1
        if capture_directions and source == 0:
            direction_errors = verify_direction_indexing(
                captured["warp_AB"], captured["warp_BA"], outputs["pred_matches_lr"],
                height=height, width=width,
            )
        parts.append(compact_pair_matches(
            outputs,
            global_source=source,
            global_target=source + 1,
            height=height,
            width=width,
        ))
    return concatenate_matches(parts), {
        "pair_model_calls": pair_calls,
        "direction_max_error": direction_errors,
    }


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    rows = value.get("rows") if isinstance(value, Mapping) else value
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError("manifest must be a row list or an object containing rows")
    return [dict(row) for row in rows]


def _load_inference_inputs(row: Mapping[str, Any], root: Path, device: str):
    path = Path(str(row["npz"]))
    if not path.is_absolute():
        path = root / path
    with np.load(path, allow_pickle=False) as saved:
        source = saved["images"]
        images = torch.from_numpy(source.copy()).float()
        if source.dtype == np.uint8:
            images /= 255.0
        intrinsics = torch.from_numpy(saved["intrinsics"].copy()).float()
    if images.ndim == 5 and images.shape[0] == 1:
        images = images[0]
    return images.to(device), intrinsics.to(device)


def load_matches(path: str | Path) -> MatchSet:
    with np.load(path, allow_pickle=False) as saved:
        return MatchSet(*(torch.from_numpy(saved[name].copy()) for name in (
            "source_index", "target_index", "source_uv", "target_uv", "overlap", "cycle_error",
        )))


def _prediction(result: OptimizationResult, native: Prediction) -> Prediction:
    return Prediction(
        depth_z=result.depth_z,
        c2w=result.c2w,
        confidence=native.confidence,
        pointmap=native.pointmap,
    )


def gradient_diagnostic(prediction: torch.Tensor, supervision) -> dict[str, Any]:
    neighbor_count = valid_neighbor_count(supervision.depth_z, supervision.valid)
    value = valid_neighbor_log_gradient_error(
        prediction, supervision.depth_z, supervision.valid,
    )
    return {
        "valid_neighbor_count": neighbor_count,
        "applicable": neighbor_count > 0,
        "valid_neighbor_log_gradient_mae": value,
    }


def _score_arm(prediction: Prediction, supervision, diagnostic: Mapping[str, Any]) -> dict[str, Any]:
    result = score_prediction(prediction, supervision)
    if diagnostic["applicable"]:
        result["valid_neighbor_log_gradient_mae"] = valid_neighbor_log_gradient_error(
            prediction.depth_z, supervision.depth_z, supervision.valid,
        )
    else:
        result["valid_neighbor_log_gradient_mae"] = None
    return result


def _mean(records: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [float(record[key]) for record in records
              if record.get(key) is not None and np.isfinite(record[key])]
    return float(np.mean(values)) if values else None


def _summarize_cases(cases: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for case in cases:
        grouped.setdefault(str(case["group_id"]), []).append(case)
    per_group = {}
    for group, records in sorted(grouped.items()):
        per_group[group] = {}
        for arm in ARMS:
            per_group[group][arm] = {
                score_name: {metric: _mean(
                    [record["scores"][arm][score_name] for record in records], metric,
                ) for metric in SCORE_METRICS}
                for score_name in ("raw", "one_window_aligned")
            }
            gradient_values = [
                record["scores"][arm]["valid_neighbor_log_gradient_mae"] for record in records
                if record["scores"][arm]["valid_neighbor_log_gradient_mae"] is not None
            ]
            per_group[group][arm]["valid_neighbor_log_gradient_mae"] = (
                float(np.mean(gradient_values)) if gradient_values else None
            )
            per_group[group][arm]["valid_neighbor_log_gradient_mae_coverage"] = {
                "applicable_cases": len(gradient_values),
                "total_cases": len(records),
                "valid_neighbor_count": sum(
                    record["gradient_diagnostic"]["valid_neighbor_count"] for record in records
                ),
            }
    equal_group = {}
    for arm in ARMS:
        equal_group[arm] = {
            score_name: {metric: _mean(
                [summary[arm][score_name] for summary in per_group.values()], metric,
            ) for metric in SCORE_METRICS}
            for score_name in ("raw", "one_window_aligned")
        }
        group_gradient_values = [
            summary[arm]["valid_neighbor_log_gradient_mae"] for summary in per_group.values()
            if summary[arm]["valid_neighbor_log_gradient_mae"] is not None
        ]
        equal_group[arm]["valid_neighbor_log_gradient_mae"] = (
            float(np.mean(group_gradient_values)) if group_gradient_values else None
        )
        equal_group[arm]["valid_neighbor_log_gradient_mae_coverage"] = {
            "applicable_groups": len(group_gradient_values),
            "total_groups": len(per_group),
            "applicable_cases": sum(
                summary[arm]["valid_neighbor_log_gradient_mae_coverage"]["applicable_cases"]
                for summary in per_group.values()
            ),
            "total_cases": sum(
                summary[arm]["valid_neighbor_log_gradient_mae_coverage"]["total_cases"]
                for summary in per_group.values()
            ),
            "valid_neighbor_count": sum(
                summary[arm]["valid_neighbor_log_gradient_mae_coverage"]["valid_neighbor_count"]
                for summary in per_group.values()
            ),
        }
    return per_group, equal_group


def _paired_native_deltas(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    result = {}
    for arm in ARMS[1:]:
        result[arm] = {}
        for score_name in ("raw", "one_window_aligned"):
            result[arm][score_name] = {}
            for metric in SCORE_METRICS:
                per_group: dict[str, list[float]] = {}
                for case in cases:
                    learned = case["scores"][arm][score_name].get(metric)
                    native = case["scores"]["native"][score_name].get(metric)
                    if learned is not None and native is not None:
                        per_group.setdefault(str(case["group_id"]), []).append(learned - native)
                result[arm][score_name][metric] = (
                    float(np.mean([np.mean(value) for value in per_group.values()]))
                    if per_group else None
                )
        per_group_gradient: dict[str, list[float]] = {}
        for case in cases:
            learned_gradient = case["scores"][arm]["valid_neighbor_log_gradient_mae"]
            native_gradient = case["scores"]["native"]["valid_neighbor_log_gradient_mae"]
            if learned_gradient is not None and native_gradient is not None:
                per_group_gradient.setdefault(str(case["group_id"]), []).append(
                    learned_gradient - native_gradient
                )
        result[arm]["valid_neighbor_log_gradient_mae"] = (
            float(np.mean([np.mean(value) for value in per_group_gradient.values()]))
            if per_group_gradient else None
        )
        result[arm]["valid_neighbor_log_gradient_mae_coverage"] = {
            "applicable_groups": len(per_group_gradient),
            "applicable_cases": sum(len(value) for value in per_group_gradient.values()),
            "total_cases": len(cases),
            "valid_neighbor_count": sum(
                case["gradient_diagnostic"]["valid_neighbor_count"] for case in cases
            ),
        }
    return result


def run_probe(
    rows: Sequence[Mapping[str, Any]],
    *,
    root: str | Path,
    output: str | Path,
    device: str,
    fit_per_group: int,
    dev_limit: int,
    smoke: bool,
    objective_kind: str = "pixel",
    matches_root: str | Path | None = None,
    fit_only: bool = False,
) -> dict[str, Any]:
    selected = select_rows(
        [dict(row) for row in rows], fit_per_group=fit_per_group,
        dev_limit=dev_limit, smoke=smoke,
    )
    if fit_only:
        selected = [row for row in selected if row["role"] == "FIT"]
    if not selected:
        raise ValueError("correspondence probe selected no FIT/DEV rows")
    if objective_kind not in ("pixel", "bearing"):
        raise ValueError("objective_kind must be pixel or bearing")
    replay_root = Path(matches_root).resolve() if matches_root is not None else None
    if replay_root is None:
        for asset in (ROMAV2_CHECKPOINT, SUPERPOINT_CHECKPOINT):
            if not asset.exists():
                raise FileNotFoundError(f"required offline matcher asset is missing: {asset}")
    root_path = Path(root)
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=False)
    matches_dir = output_path / "matches"
    predictions_dir = output_path / "predictions"
    matches_dir.mkdir()
    predictions_dir.mkdir()
    started = time.perf_counter()
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    with (_reference_context(GGPT_REFERENCE) if replay_root is None else nullcontext()):
        if replay_root is None:
            from matching import init_match_models, match_images
            models = init_match_models("romav2-base", device)
        cases = []
        total_pair_calls = 0
        first_pair_receipt = None
        for position, row in enumerate(selected, start=1):
            case_started = time.perf_counter()
            print(f"[case {position}/{len(selected)}] {row['role']} {row['id']}", flush=True)
            rgb, intrinsics = _load_inference_inputs(row, root_path, device)
            native = _load_native(row, root_path)
            depth_shape = _batched_depth(native.depth_z).shape
            if rgb.shape[0] != depth_shape[1] or rgb.shape[-2:] != depth_shape[-2:]:
                raise ValueError("matcher RGB must use native depth views and resolution")
            match_started = time.perf_counter()
            if replay_root is None:
                matches, matching_receipt = match_window(
                    models, rgb, match_images, capture_directions=first_pair_receipt is None,
                )
            else:
                matches = load_matches(replay_root / f"{row['id']}.npz")
                matching_receipt = {"pair_model_calls": 0, "direction_max_error": None}
            matching_seconds = time.perf_counter() - match_started
            total_pair_calls += matching_receipt["pair_model_calls"]
            if first_pair_receipt is None and replay_root is None:
                first_pair_receipt = {
                    "case_id": str(row["id"]),
                    "raw_direction_max": matching_receipt["direction_max_error"],
                    "gt_read": False,
                    "native_model_calls": 0,
                    "pair_model_calls": matching_receipt["pair_model_calls"],
                }
                (output_path / "first_pair_receipt.json").write_text(
                    json.dumps(first_pair_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8",
                )
            np.savez_compressed(matches_dir / f"{row['id']}.npz", **matches.numpy_dict())

            results = {}
            predictions = {}
            for arm in ARMS:
                result = optimize_geometry(
                    native.depth_z, native.c2w, intrinsics, rgb, matches,
                    arm, device, DEFAULT_STEPS, 42,
                    objective_kind=objective_kind,
                )
                results[arm] = result
                predictions[arm] = _prediction(result, native)
            native_depth = _batched_depth(native.depth_z)
            saved = {}
            for arm in ARMS[1:]:
                saved[f"log_depth_delta_{arm}"] = (
                    torch.log(results[arm].depth_z / native_depth).detach().cpu().numpy().astype(np.float32)
                )
                saved[f"c2w_{arm}"] = results[arm].c2w.detach().cpu().numpy().astype(np.float32)
            np.savez_compressed(predictions_dir / f"{row['id']}.npz", **saved)

            bearing_diagnostics = {}
            for arm in ARMS:
                fixed = shuffle_match_targets(matches, seed=42) if arm == "shuffled_joint" else matches
                bearing_diagnostics[arm] = {
                    "bearing_before": bearing_diagnostic(native.depth_z, native.c2w, intrinsics, fixed),
                    "bearing_after": bearing_diagnostic(results[arm].depth_z, results[arm].c2w, intrinsics, fixed),
                }

            # Deliberate barrier: supervision is opened only after matching and all arm predictions.
            _, supervision = load_case(row, root_path)
            native_gradient = gradient_diagnostic(predictions["native"].depth_z, supervision)
            scores = {
                arm: _score_arm(predictions[arm], supervision, native_gradient) for arm in ARMS
            }
            cases.append({
                "case_id": str(row["id"]),
                "group_id": str(row["group"]),
                "role": str(row["role"]),
                "match_count": len(matches),
                "pair_model_calls": matching_receipt["pair_model_calls"],
                "matching_seconds": matching_seconds,
                "case_seconds": time.perf_counter() - case_started,
                "gradient_diagnostic": {
                    "valid_neighbor_count": native_gradient["valid_neighbor_count"],
                    "applicable": native_gradient["applicable"],
                },
                "arms": {
                    arm: {
                        "status": results[arm].status,
                        "reason": results[arm].reason,
                        "steps_completed": results[arm].steps_completed,
                        "reprojection_before_pixels": results[arm].reprojection_before,
                        "reprojection_after_pixels": results[arm].reprojection_after,
                        "final_loss": results[arm].final_loss,
                        "optimization_seconds": results[arm].elapsed_seconds,
                        **bearing_diagnostics[arm],
                    }
                    for arm in ARMS
                },
                "scores": scores,
                "matches_npz": f"matches/{row['id']}.npz",
                "prediction_deltas_npz": f"predictions/{row['id']}.npz",
            })
            cases[-1]["paired_deltas_vs_native"] = _paired_native_deltas([cases[-1]])

    by_role = {}
    for role in ("FIT", "DEV"):
        role_cases = [case for case in cases if case["role"] == role]
        if role_cases:
            per_group, equal_group = _summarize_cases(role_cases)
            by_role[role] = {
                "row_count": len(role_cases),
                "group_ids": sorted({case["group_id"] for case in role_cases}),
                "per_group_means": per_group,
                "equal_group_means": equal_group,
                "paired_equal_group_deltas_vs_native": _paired_native_deltas(role_cases),
                "gradient_diagnostic_coverage": {
                    "applicable_cases": sum(
                        case["gradient_diagnostic"]["applicable"] for case in role_cases
                    ),
                    "total_cases": len(role_cases),
                    "valid_neighbor_count": sum(
                        case["gradient_diagnostic"]["valid_neighbor_count"] for case in role_cases
                    ),
                },
            }
    fallback_rates = {}
    for arm in ARMS[1:]:
        fallback_rates[arm] = {
            "fallback_cases": sum(case["arms"][arm]["status"] == "fallback" for case in cases),
            "rate": float(np.mean([case["arms"][arm]["status"] == "fallback" for case in cases])),
            "reasons": {
                reason: sum(case["arms"][arm]["reason"] == reason for case in cases)
                for reason in sorted({
                    case["arms"][arm]["reason"] for case in cases
                    if case["arms"][arm]["reason"] is not None
                })
            },
        }
    per_case_payload = {
        "scorer": "geometry64-score-v1",
        "gradient_metric": "valid-neighbor mean absolute log-depth-gradient error",
        "cases": cases,
    }
    (output_path / "per_case_scores.json").write_text(
        json.dumps(per_case_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    report = {
        "status": "smoke_complete" if smoke else "complete",
        "scope": "test-time frozen-RGB correspondence mechanism probe; old DEV is exploratory",
        "hypothesis_not_claim": "bounded correspondence refinement baseline, not full MegaSaM",
        "matcher": {
            "model": "romav2-base",
            "mode": "cached_replay" if replay_root is not None else "live",
            "source_matches_directory": str(replay_root) if replay_root is not None else None,
            "reference": str(GGPT_REFERENCE),
            "offline_assets": [str(ROMAV2_CHECKPOINT), str(SUPERPOINT_CHECKPOINT)],
            "input": "RGB only at native H/W; adjacent pairs once; identity hr_to_lr",
            "dense_indexing": "[target,source,pixel]",
            "source_grid": "(4,4) stride 8",
            "filters": {"overlap_min": 0.5, "cycle_error_max_pixels": 1.5},
            "maximum_per_direction": MAX_MATCHES_PER_DIRECTION,
            "first_pair_receipt": "first_pair_receipt.json" if replay_root is None else None,
        },
        "optimizer": {
            "objective_kind": objective_kind,
            "objective_semantics": (
                "target-Jacobian calibrated signed unit-bearing chordal Huber; radial antipodal penalty"
                if objective_kind == "bearing" else "normalized pixel-coordinate Huber"
            ),
            "steps": DEFAULT_STEPS,
            "learning_rate": OPTIMIZER_LR,
            "depth_delta": "0.175*(tanh(raw)-whole_window_mean(tanh(raw)))",
            "pose": "native_c2w@matrix_exp(SE3); |omega| component <=0.05; |translation| component <=0.02*medianD",
            "loss": (
                "weighted calibrated signed-bearing Huber + cheirality + fixed depth/gradient/pose priors"
                if objective_kind == "bearing" else
                "weighted normalized-coordinate Huber + cheirality + fixed depth/gradient/pose priors"
            ),
            "dev_tuning": False,
            "gt_in_prediction": False,
            "first_pose_fixed": True,
        },
        "arms": list(ARMS),
        "selected_rows": len(cases),
        "fit_only": fit_only,
        "selected_ids": [case["case_id"] for case in cases],
        "by_role": by_role,
        "fallback_rates": fallback_rates,
        "cost": {
            "pair_model_calls": total_pair_calls,
            "native_model_calls": 0,
            "wall_seconds": time.perf_counter() - started,
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if str(device).startswith("cuda") else 0
            ),
            "optimizer_steps_per_nonfallback_arm": DEFAULT_STEPS,
        },
        "per_case_scores": "per_case_scores.json",
        "matches_directory": "matches",
        "prediction_deltas_directory": "predictions",
    }
    (output_path / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fit-per-group", type=int, default=1)
    parser.add_argument("--dev-limit", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--objective-kind", choices=("pixel", "bearing"), default="pixel")
    parser.add_argument("--matches-root")
    parser.add_argument("--fit-only", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = _read_manifest(Path(args.manifest))
    run_probe(
        rows,
        root=args.root,
        output=args.output,
        device=args.device,
        fit_per_group=args.fit_per_group,
        dev_limit=args.dev_limit,
        smoke=args.smoke,
        objective_kind=args.objective_kind,
        matches_root=args.matches_root,
        fit_only=args.fit_only,
    )
    return 0


__all__ = [
    "ARMS", "MatchSet", "OptimizationResult", "apply_depth_correction",
    "apply_pose_correction", "compact_pair_matches", "concatenate_matches",
    "bearing_diagnostic", "bearing_residuals", "correspondence_objective", "gradient_diagnostic",
    "load_matches", "main", "match_window", "normalized_warp_to_pixels", "target_camera_points",
    "optimize_geometry", "reproject_matches", "reprojection_error_pixels", "run_probe",
    "shuffle_match_targets", "verify_direction_indexing",
]


if __name__ == "__main__":
    raise SystemExit(main())
