"""NumPy float64 depth and camera-pose scoring with explicit alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from round2.core.geometry64 import relative_cam2world


SCHEMA_VERSION = "geometry64-score-v1"


def _failure(result, code: str, count: int = 1) -> None:
    result["failures"].append({"code": code, "count": int(count)})


def _unit(mapping: Mapping[str, object], key: str) -> float:
    value = float(np.asarray(mapping.get(key, 1.0)))
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a finite positive scalar")
    return value


def _groups(shape, scope: str, sequence_ids: Optional[np.ndarray]) -> np.ndarray:
    # Canonical dense depth is [V,H,W] (one window) or [B,V,H,W].  Treating
    # the view axis of an unbatched tensor as windows would fit one hidden GT
    # scale per frame.  Sparse [N] and image [H,W] targets are also one window.
    batched = len(shape) >= 4
    leading = shape[0] if batched else 1
    repeats = int(np.prod(shape[1:])) if batched else int(np.prod(shape))
    if scope == "window":
        labels = np.arange(leading)
    elif scope == "sequence":
        if sequence_ids is None:
            raise ValueError("sequence_ids are required for sequence alignment")
        labels = np.asarray(sequence_ids)
        if labels.ndim != 1 or len(labels) != leading:
            raise ValueError("sequence_ids must have one entry per true window")
    else:
        raise ValueError("alignment_scope must be 'window' or 'sequence'")
    return np.repeat(labels, repeats)


def _fit_positive_scales(predicted, target, valid, groups):
    aligned = predicted.copy()
    factors = []
    for label in np.unique(groups):
        member = (groups == label) & valid
        ratio = target[member] / predicted[member]
        factor = float(np.median(ratio)) if ratio.size else None
        factors.append({"group": str(label), "scale": factor})
        if factor is not None:
            aligned[groups == label] *= factor
    return aligned, factors


def _score_depth(result, predictions, targets, alignment, alignment_scope, sequence_ids):
    pred_value, target_value = predictions.get("depth_z"), targets.get("depth_z")
    if pred_value is None:
        _failure(result, "missing_prediction_depth")
    if target_value is None:
        _failure(result, "missing_target_depth")
    if pred_value is None or target_value is None:
        return

    predicted = np.asarray(pred_value, dtype=np.float64) * _unit(predictions, "depth_unit_to_m")
    target = np.asarray(target_value, dtype=np.float64) * _unit(targets, "depth_unit_to_m")
    if predicted.ndim == target.ndim + 1 and predicted.shape[0] == 1:
        predicted = predicted[0]
    pixels = targets.get("target_pixels")
    if pixels is not None:
        indices = np.asarray(pixels, dtype=np.int64).reshape(-1)
        predicted = predicted.reshape(-1)[indices]
    if predicted.shape != target.shape:
        _failure(result, "depth_shape_mismatch")
        return

    target_flat, predicted_flat = target.reshape(-1), predicted.reshape(-1)
    requested_mask = np.ones(target.shape, dtype=bool)
    mask_value = targets.get("valid_mask", targets.get("valid"))
    if mask_value is not None:
        mask = np.asarray(mask_value, dtype=bool)
        if mask.shape != target.shape:
            _failure(result, "depth_valid_mask_shape_mismatch")
            return
        requested_mask = mask
    requested_flat = requested_mask.reshape(-1)
    requested = int(requested_flat.sum())
    result["coverage"]["depth_requested"] = requested
    finite_positive_target = np.isfinite(target_flat) & (target_flat > 0)
    target_valid = requested_flat & finite_positive_target
    prediction_valid = np.isfinite(predicted_flat) & (predicted_flat > 0)
    invalid_target = int((requested_flat & ~finite_positive_target).sum())
    invalid_prediction = int((target_valid & ~prediction_valid).sum())
    if invalid_target:
        _failure(result, "invalid_target_depth", invalid_target)
    if invalid_prediction:
        _failure(result, "invalid_prediction_depth", invalid_prediction)
    valid = target_valid & prediction_valid
    scored = int(valid.sum())
    result["coverage"]["depth_gt_valid"] = int(target_valid.sum())
    result["coverage"]["depth_scored"] = scored
    result["coverage"]["depth_ratio"] = float(scored / requested) if requested else 0.0
    if not scored:
        _failure(result, "no_scorable_depth")
        return

    error = np.abs(predicted_flat[valid] - target_flat[valid])
    result["depth_raw_mae_m"] = float(np.mean(error))
    result["depth_raw_rmse_m"] = float(np.sqrt(np.mean(error ** 2)))
    result["depth_raw_abs_rel"] = float(np.mean(error / target_flat[valid]))
    if alignment == "scale":
        group_ids = _groups(target.shape, alignment_scope, sequence_ids)
        aligned, factors = _fit_positive_scales(predicted_flat, target_flat, valid, group_ids)
        aligned_error = np.abs(aligned[valid] - target_flat[valid])
        result["depth_scale_aligned_mae_m"] = float(np.mean(aligned_error))
        result["depth_scale_aligned_rmse_m"] = float(np.sqrt(np.mean(aligned_error ** 2)))
        result["depth_scale_aligned_abs_rel"] = float(np.mean(aligned_error / target_flat[valid]))
        result["depth_scale_factors"] = [entry["scale"] for entry in factors]
        result["depth_scale_groups"] = [entry["group"] for entry in factors]


def _pose_windows(value):
    poses = np.asarray(value, dtype=np.float64)
    if poses.ndim == 3 and poses.shape[-2:] == (4, 4):
        return poses[None]
    if poses.ndim == 4 and poses.shape[-2:] == (4, 4):
        return poses
    raise ValueError("c2w must have shape (views,4,4) or (windows,views,4,4)")


def _score_pose(result, predictions, targets, alignment, alignment_scope, sequence_ids):
    pred_value, target_value = predictions.get("c2w"), targets.get("c2w")
    if pred_value is None:
        _failure(result, "missing_prediction_pose")
    if target_value is None:
        _failure(result, "missing_target_pose")
    if pred_value is None or target_value is None:
        return
    try:
        predicted, target = _pose_windows(pred_value), _pose_windows(target_value)
    except ValueError:
        _failure(result, "pose_shape_invalid")
        return
    if predicted.shape != target.shape:
        _failure(result, "pose_shape_mismatch")
        return
    windows, views = target.shape[:2]
    requested = windows * max(views - 1, 0)
    result["coverage"]["pose_requested"] = requested
    predicted = predicted.copy()
    target = target.copy()
    predicted[..., :3, 3] *= _unit(predictions, "translation_unit_to_m")
    target[..., :3, 3] *= _unit(targets, "translation_unit_to_m")
    pred_finite = np.isfinite(predicted).all(axis=(-1, -2))
    target_finite = np.isfinite(target).all(axis=(-1, -2))
    pair_valid = (pred_finite[:, :1] & pred_finite[:, 1:] &
                  target_finite[:, :1] & target_finite[:, 1:])
    invalid_prediction = int((target_finite[:, :1] & target_finite[:, 1:] &
                              ~(pred_finite[:, :1] & pred_finite[:, 1:])).sum())
    invalid_target = int((~(target_finite[:, :1] & target_finite[:, 1:])).sum())
    if invalid_target:
        _failure(result, "invalid_target_pose", invalid_target)
    if invalid_prediction:
        _failure(result, "invalid_prediction_pose", invalid_prediction)
    scored = int(pair_valid.sum())
    result["coverage"]["pose_scored"] = scored
    result["coverage"]["pose_ratio"] = float(scored / requested) if requested else 0.0
    if not scored:
        if requested:
            _failure(result, "no_scorable_pose")
        return
    pred_relative = relative_cam2world(predicted)[:, 1:]
    target_relative = relative_cam2world(target)[:, 1:]
    rotation_error = (np.swapaxes(pred_relative[..., :3, :3], -1, -2) @
                      target_relative[..., :3, :3])
    cosine = np.clip((np.trace(rotation_error, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    result["pose_rotation_deg"] = float(np.mean(np.degrees(np.arccos(cosine[pair_valid]))))
    pred_translation = pred_relative[..., :3, 3]
    target_translation = target_relative[..., :3, 3]
    raw_error = np.linalg.norm(pred_translation - target_translation, axis=-1)
    result["pose_raw_translation_m"] = float(np.mean(raw_error[pair_valid]))
    if alignment == "scale":
        # Explicit batch/window axis, unlike unbatched dense [V,H,W] depth.
        labels = (_groups((windows, views - 1, 1, 1), alignment_scope, sequence_ids)
                  .reshape(windows, views - 1))
        aligned = pred_translation.copy()
        factors = []
        for label in np.unique(labels):
            member = (labels == label) & pair_valid
            p, g = pred_translation[member], target_translation[member]
            denominator = float(np.sum(p * p))
            factor = max(0.0, float(np.sum(p * g) / denominator)) if denominator > 0 else None
            factors.append(factor)
            if factor is not None:
                aligned[labels == label] *= factor
        aligned_error = np.linalg.norm(aligned - target_translation, axis=-1)
        result["pose_scale_aligned_translation_m"] = float(np.mean(aligned_error[pair_valid]))
        result["pose_translation_scale_factors"] = factors


def score_geometry(
    predictions: Mapping[str, np.ndarray],
    targets: Mapping[str, np.ndarray],
    *,
    alignment: str = "raw",
    alignment_scope: Optional[str] = None,
    sequence_ids: Optional[np.ndarray] = None,
) -> dict:
    """Score NumPy depth/pose predictions without implicit GT scale fitting.

    ``alignment='raw'`` is metric and never fits target data.  Requesting
    ``alignment='scale'`` requires ``alignment_scope`` to be either ``window``
    or ``sequence``; aligned diagnostics are reported alongside raw metrics.
    Confidence arrays, if present, are intentionally ignored.
    """

    if alignment not in {"raw", "scale"}:
        raise ValueError("alignment must be 'raw' or 'scale'")
    if alignment == "raw" and alignment_scope is not None:
        raise ValueError("alignment_scope is only valid for explicit scale alignment")
    if alignment == "scale" and alignment_scope not in {"window", "sequence"}:
        raise ValueError("alignment_scope is required for scale alignment")
    result = {
        "schema_version": SCHEMA_VERSION,
        "alignment": alignment,
        "alignment_scope": alignment_scope,
        "coverage": {
            "depth_requested": 0, "depth_gt_valid": 0, "depth_scored": 0, "depth_ratio": 0.0,
            "pose_requested": 0, "pose_scored": 0, "pose_ratio": 0.0,
        },
        "failures": [],
        "depth_raw_mae_m": None,
        "depth_raw_rmse_m": None,
        "depth_raw_abs_rel": None,
        "pose_rotation_deg": None,
        "pose_raw_translation_m": None,
    }
    _score_depth(result, predictions, targets, alignment, alignment_scope, sequence_ids)
    _score_pose(result, predictions, targets, alignment, alignment_scope, sequence_ids)
    result["failure_count"] = len(result["failures"])
    return result


def _prediction_from_npz(archive, *, sparse_first_view: bool) -> dict:
    result = {}
    if "depth_z" in archive:
        result["depth_z"] = archive["depth_z"]
    elif "depth" in archive:
        depth = archive["depth"]
        if depth.ndim == 4 and depth.shape[0] == 1:
            # R1 sparse target_pixels refer to view zero.  Dense multiview
            # targets instead retain all views after removing only batch B=1.
            result["depth_z"] = depth[0, 0] if sparse_first_view else depth[0]
        else:
            result["depth_z"] = depth
    if "c2w" in archive:
        poses = archive["c2w"]
        result["c2w"] = poses[0] if poses.ndim == 4 and poses.shape[0] == 1 else poses
    for key in ("depth_unit_to_m", "translation_unit_to_m"):
        if key in archive:
            result[key] = archive[key]
    return result


def _target_from_npz(archive) -> dict:
    result = {}
    for key in ("depth_z", "target_depth", "depth"):
        if key in archive:
            result["depth_z"] = archive[key]
            break
    for key in ("c2w", "gt_c2w"):
        if key in archive:
            result["c2w"] = archive[key]
            break
    for source, destination in (("target_pixels", "target_pixels"), ("pixels", "target_pixels"),
                                ("valid_mask", "valid_mask")):
        if source in archive:
            result[destination] = archive[source]
    for key in ("depth_unit_to_m", "translation_unit_to_m"):
        if key in archive:
            result[key] = archive[key]
    return result


def score_npz_files(
    prediction_path: Path,
    target_path: Path,
    *,
    alignment: str = "raw",
    alignment_scope: Optional[str] = None,
    sequence_ids: Optional[np.ndarray] = None,
) -> dict:
    """Load legacy or R2 NPZ files and call :func:`score_geometry`."""

    with np.load(Path(target_path), allow_pickle=False) as target_archive:
        targets = _target_from_npz(target_archive)
    with np.load(Path(prediction_path), allow_pickle=False) as prediction_archive:
        predictions = _prediction_from_npz(
            prediction_archive, sparse_first_view="target_pixels" in targets)
    return score_geometry(predictions, targets, alignment=alignment,
                          alignment_scope=alignment_scope, sequence_ids=sequence_ids)
