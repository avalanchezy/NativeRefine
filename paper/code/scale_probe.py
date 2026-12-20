"""Group-balanced residual scale probe for frozen R2 native predictions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from round2.data.adapters import load_case
from round2.data.contracts import ObservationBatch, Prediction, SupervisionBatch
from round2.data.manifest import validate_roles
from round2.eval.score import score_geometry


FEATURE_NAMES = (
    "native_log_depth_mean",
    "native_log_depth_std",
    "native_log_depth_q05",
    "native_log_depth_q25",
    "native_log_depth_q50",
    "native_log_depth_q75",
    "native_log_depth_q95",
    "native_per_view_log_depth_mean_std",
    "native_confidence_mean",
    "native_confidence_std",
    "rgb_r_mean",
    "rgb_g_mean",
    "rgb_b_mean",
    "rgb_r_std",
    "rgb_g_std",
    "rgb_b_std",
    "rgb_abs_horizontal_gradient_mean",
    "rgb_abs_vertical_gradient_mean",
    "intrinsics_fx_over_width_mean",
    "intrinsics_fy_over_height_mean",
    "intrinsics_cx_over_width_mean",
    "intrinsics_cy_over_height_mean",
    "predicted_baseline_median_over_median_depth",
    "predicted_baseline_max_over_median_depth",
)

LAMBDAS = (0.1, 1.0, 10.0, 100.0)
RESIDUAL_CLIP = 0.35
STD_FLOOR = 1e-6
PROTOCOLS = ("depth_only", "whole_geometry")
METHODS = ("native", "FIT_pixel_constant", "FIT_group_constant", "ridge_residual")
SCORE_METRICS = (
    "depth_raw_mae_m",
    "depth_raw_rmse_m",
    "depth_raw_abs_rel",
    "pose_rotation_deg",
    "pose_raw_translation_m",
    "depth_scale_aligned_mae_m",
    "depth_scale_aligned_rmse_m",
    "depth_scale_aligned_abs_rel",
    "pose_scale_aligned_translation_m",
)


@dataclass(frozen=True)
class WindowTargets:
    targets: np.ndarray
    valid_counts: np.ndarray
    log_ratio_sums: np.ndarray


@dataclass(frozen=True)
class RidgeModel:
    base: float
    feature_mean: np.ndarray
    feature_std: np.ndarray
    coefficients: np.ndarray
    regularization: float
    solve_device: str

    def predict(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != self.coefficients.shape[0]:
            raise ValueError("features must be [windows, feature_count]")
        residual = ((values - self.feature_mean) / self.feature_std) @ self.coefficients
        return self.base + np.clip(residual, -RESIDUAL_CLIP, RESIDUAL_CLIP)


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _batched(array: np.ndarray, unbatched_ndim: int) -> np.ndarray:
    return array[None] if array.ndim == unbatched_ndim else array


def extract_features(observation: ObservationBatch, native: Prediction) -> np.ndarray:
    """Return one fixed-order observation/native feature vector per window.

    Supervision is intentionally absent from this public interface.
    """
    if observation.intrinsics is None:
        raise ValueError("intrinsics K are required for scale features")
    images = _numpy(observation.images).astype(np.float64, copy=False)
    depth = _batched(_numpy(native.depth_z), 3).astype(np.float64, copy=False)
    confidence = (np.ones_like(depth) if native.confidence is None else
                  _batched(_numpy(native.confidence), 3).astype(np.float64, copy=False))
    intrinsics = _batched(_numpy(observation.intrinsics), 3).astype(np.float64, copy=False)
    poses = _batched(_numpy(native.c2w), 3).astype(np.float64, copy=False)
    if images.shape[0] != depth.shape[0] or images.shape[1] != depth.shape[1]:
        raise ValueError("observation and native depth window/view shapes differ")
    if confidence.shape != depth.shape:
        raise ValueError("native confidence shape must match native depth")
    if intrinsics.shape[:2] != depth.shape[:2] or intrinsics.shape[-2:] != (3, 3):
        raise ValueError("intrinsics must have one 3x3 K per native view")
    if poses.shape[:2] != depth.shape[:2] or poses.shape[-2:] != (4, 4):
        raise ValueError("native c2w must have one 4x4 pose per native view")
    for name, value in (("RGB", images), ("native depth", depth),
                        ("native confidence", confidence), ("intrinsics", intrinsics),
                        ("native c2w", poses)):
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must be finite")
    if np.any(depth <= 0):
        raise ValueError("native depth must be positive for log features")

    batch, views, _, height, width = images.shape
    if depth.shape[-2:] != (height, width):
        raise ValueError("RGB and native depth spatial shapes differ")
    rows = []
    for index in range(batch):
        log_depth = np.log(depth[index])
        flat_log_depth = log_depth.reshape(-1)
        rgb = images[index]
        channel_means = rgb.mean(axis=(0, 2, 3))
        channel_stds = rgb.std(axis=(0, 2, 3))
        horizontal = np.abs(np.diff(rgb, axis=-1)).mean() if width > 1 else 0.0
        vertical = np.abs(np.diff(rgb, axis=-2)).mean() if height > 1 else 0.0
        k = intrinsics[index]
        centers = poses[index, :, :3, 3]
        baselines = np.asarray([
            np.linalg.norm(centers[left] - centers[right])
            for left, right in itertools.combinations(range(views), 2)
        ], dtype=np.float64)
        if not baselines.size:
            baselines = np.zeros(1, dtype=np.float64)
        median_depth = float(np.median(depth[index]))
        rows.append(np.asarray([
            float(flat_log_depth.mean()),
            float(flat_log_depth.std()),
            *np.quantile(flat_log_depth, (0.05, 0.25, 0.5, 0.75, 0.95)).tolist(),
            float(log_depth.mean(axis=(1, 2)).std()),
            float(confidence[index].mean()),
            float(confidence[index].std()),
            *channel_means.tolist(),
            *channel_stds.tolist(),
            float(horizontal),
            float(vertical),
            float(np.mean(k[:, 0, 0] / width)),
            float(np.mean(k[:, 1, 1] / height)),
            float(np.mean(k[:, 0, 2] / width)),
            float(np.mean(k[:, 1, 2] / height)),
            float(np.median(baselines) / median_depth),
            float(np.max(baselines) / median_depth),
        ], dtype=np.float64))
    result = np.stack(rows)
    if result.shape[1] != len(FEATURE_NAMES):
        raise RuntimeError("feature implementation does not match FEATURE_NAMES")
    return result


def compute_window_targets(supervision: SupervisionBatch, native: Prediction) -> WindowTargets:
    """Compute per-window FIT targets without shrinking requested GT support."""
    target = _batched(np.asarray(supervision.depth_z, dtype=np.float64), 3)
    valid = _batched(np.asarray(supervision.valid, dtype=bool), 3)
    predicted = _batched(_numpy(native.depth_z), 3).astype(np.float64, copy=False)
    if target.shape != valid.shape or predicted.shape != target.shape:
        raise ValueError("prediction, GT depth, and valid mask shapes must match")
    targets, counts, sums = [], [], []
    for index in range(target.shape[0]):
        support = valid[index] & np.isfinite(target[index]) & (target[index] > 0)
        count = int(support.sum())
        if count == 0:
            raise ValueError(f"FIT window {index} has no valid positive GT target")
        supported_prediction = predicted[index][support]
        if not np.all(np.isfinite(supported_prediction) & (supported_prediction > 0)):
            raise ValueError(f"native prediction is invalid at requested GT support in window {index}")
        log_ratios = np.log(target[index][support]) - np.log(supported_prediction)
        total = float(log_ratios.sum(dtype=np.float64))
        targets.append(total / count)
        counts.append(count)
        sums.append(total)
    return WindowTargets(
        targets=np.asarray(targets, dtype=np.float64),
        valid_counts=np.asarray(counts, dtype=np.int64),
        log_ratio_sums=np.asarray(sums, dtype=np.float64),
    )


def group_weights(groups: np.ndarray) -> np.ndarray:
    """Return per-window weights whose mass is equal across physical groups."""
    values = np.asarray(groups).astype(str)
    if values.ndim != 1 or not values.size:
        raise ValueError("groups must be a non-empty one-dimensional array")
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    weights = 1.0 / (len(unique) * counts[inverse].astype(np.float64))
    return weights / weights.sum(dtype=np.float64)


def _validate_training_arrays(features, targets, groups):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    g = np.asarray(groups).astype(str)
    if x.ndim != 2 or y.ndim != 1 or g.ndim != 1 or len(x) != len(y) or len(y) != len(g):
        raise ValueError("features, targets, and groups have incompatible shapes")
    if not len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("training arrays must be non-empty and finite")
    return x, y, g


def fit_ridge_model(
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    *,
    regularization: float,
    device: str | torch.device,
) -> RidgeModel:
    """Fit the group-balanced residual ridge with a real float64 torch solve."""
    x, y, g = _validate_training_arrays(features, targets, groups)
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    weights = group_weights(g)
    mean = np.sum(weights[:, None] * x, axis=0, dtype=np.float64)
    variance = np.sum(weights[:, None] * (x - mean) ** 2, axis=0, dtype=np.float64)
    std = np.maximum(np.sqrt(variance), STD_FLOOR)
    standardized = (x - mean) / std
    base = float(np.sum(weights * y, dtype=np.float64))
    requested_device = torch.device(device)
    tx = torch.as_tensor(standardized, dtype=torch.float64, device=requested_device)
    ty = torch.as_tensor(y - base, dtype=torch.float64, device=requested_device)
    tw = torch.as_tensor(weights, dtype=torch.float64, device=requested_device)
    system = tx.T @ (tw[:, None] * tx)
    system = system + float(regularization) * torch.eye(
        x.shape[1], dtype=torch.float64, device=requested_device,
    )
    right = tx.T @ (tw * ty)
    coefficients = torch.linalg.solve(system, right).detach().cpu().numpy()
    return RidgeModel(
        base=base,
        feature_mean=mean,
        feature_std=std,
        coefficients=coefficients,
        regularization=float(regularization),
        solve_device=str(requested_device),
    )


def select_ridge_model(
    features: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    *,
    device: str | torch.device,
    lambdas: Sequence[float] = LAMBDAS,
) -> tuple[RidgeModel, dict[str, Any]]:
    """Select lambda by leave-one-FIT-group-out equal-group prediction MSE."""
    x, y, g = _validate_training_arrays(features, targets, groups)
    unique_groups = sorted(np.unique(g).tolist())
    if len(unique_groups) < 2:
        raise ValueError("scale probe requires at least 2 FIT groups")
    candidate_lambdas = tuple(float(value) for value in lambdas)
    if not candidate_lambdas:
        raise ValueError("at least one lambda is required")
    lambda_results = []
    for regularization in candidate_lambdas:
        folds = []
        for heldout in unique_groups:
            test = g == heldout
            train = ~test
            fold_model = fit_ridge_model(
                x[train], y[train], g[train], regularization=regularization, device=device,
            )
            prediction = fold_model.predict(x[test])
            ridge_mse = float(np.mean((prediction - y[test]) ** 2))
            constant_mse = float(np.mean((fold_model.base - y[test]) ** 2))
            folds.append({
                "heldout_group": heldout,
                "heldout_windows": int(test.sum()),
                "ridge_mse": ridge_mse,
                "matched_group_constant_mse": constant_mse,
                "training_base": fold_model.base,
                "training_feature_mean": fold_model.feature_mean.tolist(),
                "training_feature_std": fold_model.feature_std.tolist(),
            })
        lambda_results.append({
            "lambda": regularization,
            "mean_group_mse": float(np.mean([fold["ridge_mse"] for fold in folds])),
            "matched_group_constant_mean_group_mse": float(np.mean([
                fold["matched_group_constant_mse"] for fold in folds
            ])),
            "folds": folds,
        })
    selected_index = min(
        range(len(lambda_results)),
        key=lambda index: (lambda_results[index]["mean_group_mse"], index),
    )
    selected_lambda = candidate_lambdas[selected_index]
    final_model = fit_ridge_model(
        x, y, g, regularization=selected_lambda, device=device,
    )
    report = {
        "selection": "leave-one-FIT-group-out mean group squared log-scale prediction error",
        "selected_lambda": selected_lambda,
        "selected_mean_group_mse": lambda_results[selected_index]["mean_group_mse"],
        "selected_matched_group_constant_mean_group_mse": lambda_results[selected_index][
            "matched_group_constant_mean_group_mse"
        ],
        "lambda_results": lambda_results,
    }
    return final_model, report


def partition_probe_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict], list[dict]]:
    """Select FIT/DEV rows, allow-but-exclude CAL, and refuse TEST_NEW."""
    fit, dev = [], []
    for source in rows:
        row = dict(source)
        role = str(row.get("role", ""))
        if role == "TEST_NEW":
            raise ValueError("TEST_NEW rows are forbidden in the scale probe")
        if role == "FIT":
            fit.append(row)
        elif role == "DEV":
            dev.append(row)
        elif role != "CAL":
            raise ValueError(f"unsupported scale-probe role: {role!r}")
    if not fit or not dev:
        raise ValueError("scale probe requires both FIT and DEV rows")
    return fit, dev


def apply_window_scales(native: Prediction, alphas: np.ndarray, protocol: str) -> Prediction:
    """Apply one shared metric scale per window to depth and optionally centers."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")
    depth = native.depth_z if native.depth_z.ndim == 4 else native.depth_z[None]
    poses = native.c2w if native.c2w.ndim == 4 else native.c2w[None]
    alpha = torch.as_tensor(alphas, dtype=depth.dtype, device=depth.device).reshape(-1)
    if len(alpha) != depth.shape[0]:
        raise ValueError("one log scale is required per prediction window")
    scales = alpha.exp()
    scaled_depth = depth * scales[:, None, None, None]
    scaled_poses = poses.clone()
    if protocol == "whole_geometry":
        first = scaled_poses[:, :1, :3, 3].clone()
        centers = scaled_poses[:, :, :3, 3]
        scaled_poses[:, :, :3, 3] = first + scales[:, None, None] * (centers - first)
    confidence = native.confidence
    pointmap = native.pointmap
    return Prediction(scaled_depth, scaled_poses, confidence, pointmap)


def score_prediction(prediction: Prediction, supervision: SupervisionBatch) -> dict[str, Any]:
    """Score raw and explicit one-window aligned geometry on full GT support."""
    predicted = {
        "depth_z": _numpy(prediction.depth_z).astype(np.float64, copy=False),
        "c2w": _numpy(prediction.c2w).astype(np.float64, copy=False),
    }
    target = {
        "depth_z": np.asarray(supervision.depth_z, dtype=np.float64),
        "valid_mask": np.asarray(supervision.valid, dtype=bool),
        "c2w": np.asarray(supervision.c2w, dtype=np.float64),
    }
    scores = {
        "raw": score_geometry(predicted, target, alignment="raw"),
        "one_window_aligned": score_geometry(
            predicted, target, alignment="scale", alignment_scope="window",
        ),
    }
    for mode, result in scores.items():
        if result["failures"]:
            raise ValueError(f"{mode} geometry scoring failed: {result['failures']}")
    return scores


def _load_native(row: Mapping[str, Any], root: Path) -> Prediction:
    path = Path(str(row["native_cache"]))
    if not path.is_absolute():
        path = root / path
    with np.load(path, allow_pickle=False) as saved:
        if "depth_z" in saved:
            depth = saved["depth_z"].copy()
        elif "depth" in saved:
            depth = saved["depth"].copy()
        else:
            raise ValueError(f"native cache {path} needs depth_z or depth")
        if "c2w" not in saved:
            raise ValueError(f"native cache {path} needs c2w")
        c2w = saved["c2w"].copy()
        confidence = saved["confidence"].copy() if "confidence" in saved else None
        pointmap = saved["pointmap"].copy() if "pointmap" in saved else None
    return Prediction(
        torch.from_numpy(depth),
        torch.from_numpy(c2w),
        None if confidence is None else torch.from_numpy(confidence),
        None if pointmap is None else torch.from_numpy(pointmap),
    )


def _metric_group_mean(cases: Sequence[Mapping[str, Any]], method: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for protocol in PROTOCOLS:
        result[protocol] = {}
        for score_name in ("raw", "one_window_aligned"):
            values: dict[str, list[dict[str, Any]]] = {}
            for case in cases:
                values.setdefault(str(case["group_id"]), []).append(
                    case["scores"][method][protocol][score_name]
                )
            summary = {}
            for metric in SCORE_METRICS:
                group_means = []
                for group_records in values.values():
                    finite_values = [float(record[metric]) for record in group_records
                                     if record.get(metric) is not None and np.isfinite(record[metric])]
                    if finite_values:
                        group_means.append(float(np.mean(finite_values)))
                summary[metric] = float(np.mean(group_means)) if group_means else None
            result[protocol][score_name] = summary
    return result


def _paired_group_deltas(cases: Sequence[Mapping[str, Any]], reference: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for protocol in PROTOCOLS:
        result[protocol] = {}
        for score_name in ("raw", "one_window_aligned"):
            summary = {}
            for metric in SCORE_METRICS:
                per_group: dict[str, list[float]] = {}
                for case in cases:
                    learned = case["scores"]["ridge_residual"][protocol][score_name].get(metric)
                    control = case["scores"][reference][protocol][score_name].get(metric)
                    if learned is not None and control is not None and np.isfinite(learned) and np.isfinite(control):
                        per_group.setdefault(str(case["group_id"]), []).append(float(learned - control))
                summary[metric] = (float(np.mean([np.mean(group) for group in per_group.values()]))
                                   if per_group else None)
            result[protocol][score_name] = summary
    return result


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = document.get("rows") if isinstance(document, Mapping) else document
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError("manifest must be a row list or an object containing rows")
    return [dict(row) for row in rows]


def run_probe(
    rows: Sequence[Mapping[str, Any]],
    *,
    root: str | Path,
    output: str | Path,
    device: str,
) -> dict[str, Any]:
    """Extract scalar tables, fit on FIT only, and score every DEV row."""
    rows = [dict(row) for row in rows]
    fit_rows, dev_rows = partition_probe_rows(rows)
    validate_roles(rows)
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=False)
    root_path = Path(root)

    all_features, all_case_ids, all_groups, all_roles = [], [], [], []
    fit_features, fit_targets, fit_groups = [], [], []
    fit_counts, fit_sums = [], []
    dev_features: dict[str, np.ndarray] = {}
    selected_rows = fit_rows + dev_rows
    for position, row in enumerate(selected_rows, start=1):
        print(f"[features {position}/{len(selected_rows)}] {row['role']} {row['id']}", flush=True)
        observation, supervision = load_case(row, root_path)
        native = _load_native(row, root_path)
        features = extract_features(observation, native)
        windows = features.shape[0]
        all_features.append(features)
        all_case_ids.extend([str(row["id"])] * windows)
        all_groups.extend([str(row["group"])] * windows)
        all_roles.extend([str(row["role"])] * windows)
        if row["role"] == "FIT":
            targets = compute_window_targets(supervision, native)
            if len(targets.targets) != windows:
                raise ValueError("FIT feature and target window counts differ")
            fit_features.append(features)
            fit_targets.append(targets.targets)
            fit_groups.extend([str(row["group"])] * windows)
            fit_counts.append(targets.valid_counts)
            fit_sums.append(targets.log_ratio_sums)
        else:
            dev_features[str(row["id"])] = features

    feature_table = np.concatenate(all_features, axis=0)
    x_fit = np.concatenate(fit_features, axis=0)
    y_fit = np.concatenate(fit_targets)
    groups_fit = np.asarray(fit_groups)
    counts_fit = np.concatenate(fit_counts)
    sums_fit = np.concatenate(fit_sums)
    pixel_constant = float(sums_fit.sum(dtype=np.float64) / counts_fit.sum(dtype=np.int64))
    fit_group_constant = float(np.sum(group_weights(groups_fit) * y_fit, dtype=np.float64))
    model, cv_report = select_ridge_model(x_fit, y_fit, groups_fit, device=device)
    if not np.isclose(model.base, fit_group_constant, rtol=0, atol=1e-12):
        raise RuntimeError("ridge base and FIT group constant diverged")

    cases = []
    for position, row in enumerate(dev_rows, start=1):
        print(f"[evaluate {position}/{len(dev_rows)}] DEV {row['id']}", flush=True)
        _, supervision = load_case(row, root_path)
        native = _load_native(row, root_path)
        features = dev_features[str(row["id"])]
        alpha_by_method = {
            "native": np.zeros(features.shape[0], dtype=np.float64),
            "FIT_pixel_constant": np.full(features.shape[0], pixel_constant, dtype=np.float64),
            "FIT_group_constant": np.full(features.shape[0], fit_group_constant, dtype=np.float64),
            "ridge_residual": model.predict(features),
        }
        scores = {}
        for method in METHODS:
            scores[method] = {}
            for protocol in PROTOCOLS:
                prediction = apply_window_scales(native, alpha_by_method[method], protocol)
                scores[method][protocol] = score_prediction(prediction, supervision)
        cases.append({
            "case_id": str(row["id"]),
            "group_id": str(row["group"]),
            "predicted_log_scales": {key: value.tolist() for key, value in alpha_by_method.items()},
            "scores": scores,
        })

    equal_group_metrics = {method: _metric_group_mean(cases, method) for method in METHODS}
    paired_deltas = {
        reference: _paired_group_deltas(cases, reference)
        for reference in ("FIT_pixel_constant", "FIT_group_constant")
    }
    model_payload = {
        "model": "group_balanced_ridge_scale_residual",
        "feature_names": list(FEATURE_NAMES),
        "base_log_scale": model.base,
        "feature_mean": model.feature_mean.tolist(),
        "feature_std": model.feature_std.tolist(),
        "coefficients": model.coefficients.tolist(),
        "lambda": model.regularization,
        "residual_clip": RESIDUAL_CLIP,
        "std_floor": STD_FLOOR,
        "solve_dtype": "torch.float64",
        "solve_device": model.solve_device,
        "fit_windows": int(len(y_fit)),
        "fit_groups": int(len(np.unique(groups_fit))),
        "fit_valid_pixel_count": int(counts_fit.sum()),
        "fit_log_ratio_sum": float(sums_fit.sum()),
        "FIT_pixel_constant": pixel_constant,
        "FIT_group_constant": fit_group_constant,
        "lambda_selection": cv_report,
    }
    per_case_payload = {
        "scorer": "geometry64-score-v1",
        "alignment_diagnostic": "one scale per complete window",
        "cases": cases,
    }
    report = {
        "status": "complete",
        "scope": "FIT-selected old-DEV research probe; not a fresh external test",
        "feature_names": list(FEATURE_NAMES),
        "fit_groups": sorted({str(row["group"]) for row in fit_rows}),
        "dev_groups": sorted({str(row["group"]) for row in dev_rows}),
        "fit_rows": len(fit_rows),
        "dev_rows": len(dev_rows),
        "excluded_cal_rows": sum(row["role"] == "CAL" for row in rows),
        "controls": list(METHODS),
        "protocols": list(PROTOCOLS),
        "model": model_payload,
        "equal_group_metrics": equal_group_metrics,
        "paired_deltas_vs_constants": paired_deltas,
        "per_case_scores": "per_case_scores.json",
        "feature_target_table": "feature_targets.npz",
    }
    (output_path / "model.json").write_text(
        json.dumps(model_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    (output_path / "per_case_scores.json").write_text(
        json.dumps(per_case_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    (output_path / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    np.savez(
        output_path / "feature_targets.npz",
        features=feature_table,
        feature_names=np.asarray(FEATURE_NAMES),
        case_ids=np.asarray(all_case_ids),
        groups=np.asarray(all_groups),
        roles=np.asarray(all_roles),
        fit_features=x_fit,
        targets=y_fit,
        valid_counts=counts_fit,
        log_ratio_sums=sums_fit,
        fit_target_groups=groups_fit,
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = _read_manifest(Path(args.manifest))
    run_probe(rows, root=args.root, output=args.output, device=args.device)
    return 0


__all__ = [
    "FEATURE_NAMES", "LAMBDAS", "RESIDUAL_CLIP", "RidgeModel", "WindowTargets",
    "apply_window_scales", "compute_window_targets", "extract_features",
    "fit_ridge_model", "group_weights", "main", "partition_probe_rows",
    "run_probe", "score_prediction", "select_ridge_model",
]


if __name__ == "__main__":
    raise SystemExit(main())
