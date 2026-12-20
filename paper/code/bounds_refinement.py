"""Matched boundedness/prior controls for the frozen joint refiner.

The bounded, original-prior arm intentionally mirrors the deployed joint arm
operation-for-operation.  The other arms alter only tanh boundedness and/or a
single multiplier on the same quadratic priors.  This prediction API accepts no
ground truth or scoring supervision.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch.nn import functional as F


import correspondence_probe as _sem


ARMS = ("bounded", "unbounded", "bounded_weak", "unbounded_weak")
WEAK_PRIOR_FACTOR = 0.01


@dataclass(frozen=True)
class ArmSpec:
    bounded: bool
    prior_factor: float


@dataclass(frozen=True)
class CompactState:
    arm: str
    bounded: bool
    prior_factor: float
    depth_raw: torch.Tensor
    pose_raw: torch.Tensor
    c2w: torch.Tensor
    status: str
    reason: str | None
    steps_completed: int


@dataclass(frozen=True)
class ControlResult:
    geometry: _sem.OptimizationResult
    state: CompactState
    diagnostics: dict[str, Any]


def arm_spec(arm: str) -> ArmSpec:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    return ArmSpec(
        bounded=arm.startswith("bounded"),
        prior_factor=WEAK_PRIOR_FACTOR if arm.endswith("_weak") else 1.0,
    )


def apply_control_depth_correction(
    native_depth: torch.Tensor,
    depth_raw: torch.Tensor,
    *,
    bounded: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode a centered coarse log-depth field with or without tanh."""
    depth = _sem._batched_depth(native_depth)
    normalized = torch.tanh(depth_raw) if bounded else depth_raw
    coarse_delta = 0.175 * (
        normalized - normalized.mean(dim=(1, 2, 3), keepdim=True)
    )
    batch, views, height, width = depth.shape
    full_delta = F.interpolate(
        coarse_delta.reshape(batch * views, 1, *coarse_delta.shape[-2:]),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).reshape(batch, views, height, width)
    full_delta = full_delta - full_delta.mean(dim=(1, 2, 3), keepdim=True)
    return depth * torch.exp(full_delta), coarse_delta, full_delta


def _apply_control_pose_correction(
    native_c2w: torch.Tensor,
    pose_raw: torch.Tensor,
    *,
    median_depth: torch.Tensor,
    bounded: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    poses = _sem._batched_poses(native_c2w)
    if pose_raw.shape != (poses.shape[1] - 1, 6):
        raise ValueError("pose_raw must contain one 6D correction for every non-first view")
    normalized = torch.tanh(pose_raw) if bounded else pose_raw
    omega = 0.05 * normalized[:, :3]
    scale = torch.as_tensor(median_depth, device=poses.device, dtype=poses.dtype)
    translation = 0.02 * scale * normalized[:, 3:]
    update = torch.matrix_exp(_sem._se3_generator(omega, translation))
    corrected = poses.clone()
    corrected[:, 1:] = poses[:, 1:] @ update.unsqueeze(0)
    return corrected, normalized


def _state(
    arm: str,
    depth_raw: torch.Tensor,
    pose_raw: torch.Tensor,
    c2w: torch.Tensor,
    status: str,
    reason: str | None,
    steps_completed: int,
) -> CompactState:
    spec = arm_spec(arm)
    return CompactState(
        arm=arm,
        bounded=spec.bounded,
        prior_factor=spec.prior_factor,
        depth_raw=depth_raw.detach().cpu().to(torch.float32).clone(),
        pose_raw=pose_raw.detach().cpu().to(torch.float32).clone(),
        # Pose state is tiny; preserve its scoring dtype for exact replay.
        c2w=c2w.detach().cpu().clone(),
        status=status,
        reason=reason,
        steps_completed=steps_completed,
    )


def _diagnostics(
    arm: str,
    depth_raw: torch.Tensor,
    pose_raw: torch.Tensor,
    full_delta: torch.Tensor,
    median_depth: torch.Tensor,
) -> dict[str, Any]:
    spec = arm_spec(arm)
    normalized_pose = torch.tanh(pose_raw) if spec.bounded else pose_raw
    rotation = 0.05 * normalized_pose[:, :3]
    translation = 0.02 * median_depth * normalized_pose[:, 3:]
    absolute_depth = full_delta.abs()
    absolute_rotation = rotation.abs()
    absolute_translation = translation.abs()
    translation_bound = 0.02 * float(median_depth.item())
    values: dict[str, Any] = {
        "initialization": "zeros",
        "bounded": spec.bounded,
        "prior_factor": spec.prior_factor,
        "depth_log_delta_max_abs": float(absolute_depth.max().item()),
        "depth_log_delta_mean_abs": float(absolute_depth.mean().item()),
        "depth_log_delta_rms": float(full_delta.square().mean().sqrt().item()),
        "rotation_generator_max_abs_rad": float(absolute_rotation.max().item()) if rotation.numel() else 0.0,
        "translation_generator_max_abs": float(absolute_translation.max().item()) if translation.numel() else 0.0,
        "reference_depth_centered_span_bound": 0.35,
        "reference_rotation_component_bound_rad": 0.05,
        "reference_translation_component_bound": translation_bound,
    }
    if spec.bounded:
        values.update({
            "depth_latent_saturation_fraction": float(
                (torch.tanh(depth_raw).abs() >= 0.95).float().mean().item()
            ),
            "pose_latent_saturation_fraction": float(
                (torch.tanh(pose_raw).abs() >= 0.95).float().mean().item()
            ) if pose_raw.numel() else 0.0,
            "depth_bound_utilization": float(absolute_depth.max().item() / 0.35),
            "rotation_bound_utilization": float(absolute_rotation.max().item() / 0.05) if rotation.numel() else 0.0,
            "translation_bound_utilization": (
                float(absolute_translation.max().item() / translation_bound)
                if translation.numel() and translation_bound > 0 else 0.0
            ),
        })
    else:
        values.update({
            "depth_reference_bound_exceedance_fraction": float((absolute_depth > 0.35).float().mean().item()),
            "rotation_reference_bound_exceedance_fraction": float((absolute_rotation > 0.05).float().mean().item()) if rotation.numel() else 0.0,
            "translation_reference_bound_exceedance_fraction": float((absolute_translation > translation_bound).float().mean().item()) if translation.numel() else 0.0,
        })
    return values


def replay(
    native_depth: torch.Tensor,
    state: CompactState,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct the scored depth and return the exactly stored final poses."""
    depth_raw = state.depth_raw.to(device=native_depth.device, dtype=torch.float32)
    if state.status == "fallback":
        reconstructed = _sem._batched_depth(native_depth).clone()
    else:
        reconstructed, _, _ = apply_control_depth_correction(
            native_depth.to(dtype=torch.float32), depth_raw, bounded=state.bounded,
        )
        reconstructed = reconstructed.to(dtype=native_depth.dtype)
    poses = state.c2w.to(device=native_depth.device)
    return reconstructed, poses


def refine_control(
    depth: torch.Tensor,
    c2w: torch.Tensor,
    K: torch.Tensor,
    rgb: torch.Tensor,
    matches: _sem.MatchSet,
    arm: str,
    device: str | torch.device,
    steps: int = 80,
) -> ControlResult:
    """Run one matched control without accepting scoring supervision."""
    spec = arm_spec(arm)
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    started = time.perf_counter()
    depth_input = _sem._batched_depth(depth)
    pose_input = _sem._batched_poses(c2w)
    resolved = torch.device(device)
    native_depth = depth_input.to(resolved, dtype=torch.float32)
    native_pose = pose_input.to(resolved, dtype=torch.float32)
    intrinsics = _sem._view_intrinsics(K).to(resolved, dtype=torch.float32)
    images = rgb.to(resolved, dtype=torch.float32)
    if images.ndim != 4 or images.shape[0] != native_depth.shape[1] or images.shape[-2:] != native_depth.shape[-2:]:
        raise ValueError("RGB must be [V,3,H,W] at native depth resolution")
    if torch.any(~torch.isfinite(native_depth)) or torch.any(native_depth <= 0):
        raise ValueError("native depth must be finite and positive")
    fixed_matches = matches.to(resolved)
    before = _sem.reprojection_error_pixels(native_depth, native_pose, intrinsics, fixed_matches)
    median_depth = native_depth.median().detach()
    patch_height = native_depth.shape[-2] // _sem.PATCH_SIZE
    patch_width = native_depth.shape[-1] // _sem.PATCH_SIZE
    depth_raw = torch.zeros(
        1, native_depth.shape[1], patch_height, patch_width,
        device=resolved, requires_grad=True,
    )
    pose_raw = torch.zeros(
        native_depth.shape[1] - 1, 6, device=resolved, requires_grad=True,
    )

    if len(matches) < _sem.MIN_MATCHES:
        geometry = _sem._fallback(
            depth_input, pose_input, "low_match", started=started,
            reprojection_before=before,
        )
        state = _state(arm, depth_raw, pose_raw, geometry.c2w, geometry.status, geometry.reason, 0)
        _, _, full_delta = apply_control_depth_correction(native_depth, depth_raw, bounded=spec.bounded)
        return ControlResult(geometry, state, _diagnostics(arm, depth_raw, pose_raw, full_delta, median_depth))

    parameters = [depth_raw, pose_raw]
    optimizer = torch.optim.Adam(parameters, lr=_sem.OPTIMIZER_LR)
    completed = 0
    final_loss = None
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        corrected_depth, coarse_delta, _ = apply_control_depth_correction(
            native_depth, depth_raw, bounded=spec.bounded,
        )
        if spec.bounded:
            # Keep the frozen arm's exact call path and operation ordering.
            corrected_pose = _sem.apply_pose_correction(
                native_pose, pose_raw, median_depth=median_depth,
            )
            normalized_pose = torch.tanh(pose_raw)
        else:
            corrected_pose, normalized_pose = _apply_control_pose_correction(
                native_pose, pose_raw, median_depth=median_depth, bounded=False,
            )
        prior = 0.01 * coarse_delta.square().mean() + 0.01 * _sem._coarse_gradient_prior(coarse_delta)
        prior = prior + 0.001 * normalized_pose.square().mean()
        if spec.prior_factor != 1.0:
            prior = spec.prior_factor * prior
        match_loss, _ = _sem.correspondence_objective(
            corrected_depth, corrected_pose, intrinsics, fixed_matches,
            median_depth=median_depth, objective_kind="pixel",
        )
        loss = match_loss + prior
        if not torch.isfinite(loss):
            geometry = _sem._fallback(
                depth_input, pose_input, "numerical_nonfinite", started=started,
                reprojection_before=before, steps_completed=completed,
            )
            state = _state(arm, torch.zeros_like(depth_raw), torch.zeros_like(pose_raw), geometry.c2w, geometry.status, geometry.reason, completed)
            _, _, full_delta = apply_control_depth_correction(native_depth, torch.zeros_like(depth_raw), bounded=spec.bounded)
            return ControlResult(geometry, state, _diagnostics(arm, torch.zeros_like(depth_raw), torch.zeros_like(pose_raw), full_delta, median_depth))
        loss.backward()
        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
            geometry = _sem._fallback(
                depth_input, pose_input, "numerical_nonfinite", started=started,
                reprojection_before=before, steps_completed=completed,
            )
            state = _state(arm, torch.zeros_like(depth_raw), torch.zeros_like(pose_raw), geometry.c2w, geometry.status, geometry.reason, completed)
            _, _, full_delta = apply_control_depth_correction(native_depth, torch.zeros_like(depth_raw), bounded=spec.bounded)
            return ControlResult(geometry, state, _diagnostics(arm, torch.zeros_like(depth_raw), torch.zeros_like(pose_raw), full_delta, median_depth))
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in parameters):
            geometry = _sem._fallback(
                depth_input, pose_input, "numerical_nonfinite", started=started,
                reprojection_before=before, steps_completed=completed + 1,
            )
            state = _state(arm, torch.zeros_like(depth_raw), torch.zeros_like(pose_raw), geometry.c2w, geometry.status, geometry.reason, completed + 1)
            _, _, full_delta = apply_control_depth_correction(native_depth, torch.zeros_like(depth_raw), bounded=spec.bounded)
            return ControlResult(geometry, state, _diagnostics(arm, torch.zeros_like(depth_raw), torch.zeros_like(pose_raw), full_delta, median_depth))
        completed = step + 1
        final_loss = float(loss.detach().item())

    corrected_depth, _, full_delta = apply_control_depth_correction(
        native_depth, depth_raw, bounded=spec.bounded,
    )
    corrected_pose = (
        _sem.apply_pose_correction(native_pose, pose_raw, median_depth=median_depth)
        if spec.bounded
        else _apply_control_pose_correction(
            native_pose, pose_raw, median_depth=median_depth, bounded=False,
        )[0]
    )
    after = _sem.reprojection_error_pixels(corrected_depth, corrected_pose, intrinsics, fixed_matches)
    geometry = _sem.OptimizationResult(
        depth_z=corrected_depth.detach().to(depth.device, dtype=depth.dtype),
        c2w=corrected_pose.detach().to(c2w.device, dtype=c2w.dtype),
        status="complete",
        reason=None,
        steps_completed=completed,
        reprojection_before=before,
        reprojection_after=after,
        final_loss=final_loss,
        elapsed_seconds=time.perf_counter() - started,
    )
    state = _state(
        arm, depth_raw, pose_raw, geometry.c2w, geometry.status,
        geometry.reason, completed,
    )
    diagnostics = _diagnostics(arm, depth_raw, pose_raw, full_delta, median_depth)
    return ControlResult(geometry, state, diagnostics)


__all__ = [
    "ARMS", "ArmSpec", "CompactState", "ControlResult", "arm_spec",
    "apply_control_depth_correction", "refine_control", "replay",
]
