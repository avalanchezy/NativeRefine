"""Matched fixed-camera dense controls built from the frozen scale-transfer refit.

These are composed reconstructions.  In particular, a BA camera tensor paired
with native or refitted dense depth is not dense output produced by BA.
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import torch


HERE = Path(__file__).resolve().parent

import scale_transfer_refinement as _scale


_sem = _scale._sem
_parent = _scale._parent
_prior = _scale._prior
MechanismResult = _scale.MechanismResult
MechanismState = _scale.MechanismState
REFIT_STEPS = _scale.REFIT_STEPS


def _source_reason(status: str, reason: str | None) -> str | None:
    if status == "complete":
        return None
    return f"source_{status}:{reason or 'unspecified'}"


def _camera_precision(c2w: torch.Tensor) -> dict[str, object]:
    pose = _sem._batched_poses(c2w)
    roundtrip = pose.to(torch.float32).to(pose.dtype)
    return {
        "emitted_camera_dtype": str(pose.dtype),
        "refit_operator_camera_dtype": "torch.float32",
        "camera_float32_roundtrip_max_abs": float((roundtrip - pose).abs().max().item()),
        "precision_convention": (
            "emit the exact source camera tensor; the frozen depth refit evaluates "
            "its objective with a float32 camera view"
        ),
    }


def _native_stage(
    native_depth: torch.Tensor,
    fixed_c2w: torch.Tensor,
    K: torch.Tensor | None,
    matches,
    *,
    arm: str,
    camera_source: str,
) -> MechanismResult:
    """Create the zero-correction stage expected by ``refit_depth``."""
    depth = _sem._batched_depth(native_depth)
    pose = _sem._batched_poses(fixed_c2w)
    if depth.shape[:2] != pose.shape[:2]:
        raise ValueError("native depth and fixed cameras must have identical window/view axes")
    view_count, height, width = depth.shape[1:]
    fixed = matches.to("cpu")
    _, components = _prior.component_pose_mask(fixed, view_count, "cpu")
    keys = _scale._unique_sources(fixed)
    assignment = _scale.nuisance_component_index(fixed, components)
    counts = [int((assignment == index).sum().item()) for index in range(len(components))]
    depth_raw = torch.zeros(1, view_count, height // _sem.PATCH_SIZE, width // _sem.PATCH_SIZE)
    pose_raw = torch.zeros(max(view_count - 1, 0), 6)
    nuisance_raw = torch.zeros(len(keys))
    nuisance_index = _parent._source_nuisance_index(fixed)
    before = None
    if K is not None and len(fixed):
        # This is metadata only.  Use one bounded CPU path so fresh callers may
        # supply CUDA-resident native tensors without mixing devices here.
        before = _sem.reprojection_error_pixels(
            depth.detach().cpu().to(torch.float32),
            pose.detach().cpu().to(torch.float32),
            _sem._view_intrinsics(K).detach().cpu().to(torch.float32), fixed,
        )
    geometry = _sem.OptimizationResult(
        depth.clone(), pose.clone(), "complete", None, 0, before, before, None, 0.0,
    )
    state = _parent._state(
        arm, depth_raw, pose_raw, nuisance_raw, nuisance_index, geometry,
    )
    records = [
        {
            "component_index": index,
            "views": component,
            "unique_source_count": counts[index],
            "ell_mean": 0.0 if counts[index] else None,
            "ell_max_abs": 0.0 if counts[index] else None,
            "combined_delta_ell_mean_stage1": 0.0 if counts[index] else None,
            "combined_delta_ell_mean_final": 0.0 if counts[index] else None,
        }
        for index, component in enumerate(components)
    ]
    diagnostics = {
        "arm": arm,
        "camera_source": camera_source,
        "composition_not_dense_ba_output": True,
        "persistent_depth_reference": "native_depth",
        "native_start_depth_initialization": "all_zero_bounded_log_depth_raw",
        "camera_optimization": False,
        "match_count": len(fixed),
        "components": components,
        "component_anchor_views": [component[0] for component in components],
        "per_component_nuisance": records,
        "nuisance_unique_source_count": len(keys),
        "stage1_kind": "synthetic_native_start_fixed_camera_composition",
        "stage1_steps_requested": 0,
        "stage1_steps_completed": 0,
        "refit_steps_requested": 0,
        "refit_steps_completed": 0,
        "fallback_stage": None,
        "emitted_reprojection_after_pixels": before,
        "latent_reprojection_after_pixels": before,
        "camera_pair_receipt_applicable": True,
        **_camera_precision(pose),
    }
    return MechanismResult(geometry, state, diagnostics)


def _native_fallback(
    native_depth: torch.Tensor,
    native_c2w: torch.Tensor,
    matches,
    *,
    arm: str,
    camera_source: str,
    reason: str,
) -> MechanismResult:
    started = time.perf_counter()
    stage = _native_stage(
        native_depth, native_c2w, None, matches, arm=arm, camera_source=camera_source,
    )
    geometry = _sem._fallback(
        _sem._batched_depth(native_depth), _sem._batched_poses(native_c2w), reason,
        started=started, steps_completed=0,
    )
    state = _parent._state(
        arm, torch.zeros_like(stage.state.depth_raw), torch.zeros_like(stage.state.pose_raw),
        torch.zeros_like(stage.state.nuisance_raw), stage.state.nuisance_index, geometry,
    )
    diagnostics = dict(stage.diagnostics)
    diagnostics.update({
        "fallback_stage": "pre_refit",
        "camera_pair_receipt_applicable": False,
        "camera_tensor_preserved_exact": False,
        "refit_steps_requested": REFIT_STEPS if arm.endswith("refit") else 0,
        "refit_steps_completed": 0,
    })
    return MechanismResult(geometry, state, diagnostics)


def compose_native_depth(
    native_depth: torch.Tensor,
    native_c2w: torch.Tensor,
    fixed_c2w: torch.Tensor,
    matches,
    *,
    arm: str,
    camera_source: str,
    source_status: str = "complete",
    source_reason: str | None = None,
    device: str | torch.device = "cpu",
) -> MechanismResult:
    """Pair exact full native depth with an exact saved camera tensor."""
    del device
    reason = _source_reason(source_status, source_reason)
    if reason is not None:
        return _native_fallback(
            native_depth, native_c2w, matches, arm=arm,
            camera_source=camera_source, reason=reason,
        )
    if len(matches) < _sem.MIN_MATCHES:
        return _native_fallback(
            native_depth, native_c2w, matches, arm=arm,
            camera_source=camera_source, reason="low_match",
        )
    result = _native_stage(
        native_depth, fixed_c2w, None, matches, arm=arm, camera_source=camera_source,
    )
    result.diagnostics["camera_tensor_preserved_exact"] = torch.equal(
        result.geometry.c2w, _sem._batched_poses(fixed_c2w)
    )
    return result


def refit_native_start(
    native_depth: torch.Tensor,
    native_c2w: torch.Tensor,
    fixed_c2w: torch.Tensor,
    K: torch.Tensor,
    rgb: torch.Tensor,
    matches,
    *,
    arm: str,
    camera_source: str,
    source_status: str = "complete",
    source_reason: str | None = None,
    device: str | torch.device = "cuda",
) -> MechanismResult:
    """Run the frozen 80-step depth-only refit from zero native correction.

    ``native_c2w`` is deliberately passed as the refitter's positional camera
    input so its existing numerical fallback returns true native geometry.
    ``fixed_c2w`` exists only in the synthetic stage and is frozen by refit.
    """
    reason = _source_reason(source_status, source_reason)
    if reason is not None:
        return _native_fallback(
            native_depth, native_c2w, matches, arm=arm,
            camera_source=camera_source, reason=reason,
        )
    if len(matches) < _sem.MIN_MATCHES:
        return _native_fallback(
            native_depth, native_c2w, matches, arm=arm,
            camera_source=camera_source, reason="low_match",
        )
    stage = _native_stage(
        native_depth, fixed_c2w, K, matches, arm=arm, camera_source=camera_source,
    )
    result = _scale.refit_depth(
        native_depth, native_c2w, K, rgb, matches,
        stage1=stage, arm=arm, device=device,
    )
    diagnostics = dict(result.diagnostics)
    diagnostics.update({
        "camera_source": camera_source,
        "composition_not_dense_ba_output": True,
        "persistent_depth_reference": "native_depth",
        "native_start_depth_initialization": "all_zero_bounded_log_depth_raw",
        "camera_optimization": False,
        "camera_pair_receipt_applicable": result.geometry.status == "complete",
        "camera_tensor_preserved_exact": (
            result.geometry.status == "complete"
            and torch.equal(
                result.geometry.c2w.detach().cpu(),
                _sem._batched_poses(fixed_c2w).detach().cpu(),
            )
            and torch.equal(
                result.state.c2w.detach().cpu(),
                _sem._batched_poses(fixed_c2w).detach().cpu(),
            )
        ),
        **_camera_precision(fixed_c2w),
    })
    return MechanismResult(result.geometry, result.state, diagnostics)


__all__ = [
    "MechanismResult", "MechanismState", "REFIT_STEPS",
    "compose_native_depth", "refit_native_start",
]
