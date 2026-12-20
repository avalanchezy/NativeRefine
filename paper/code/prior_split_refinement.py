"""Exploratory bounded refiner with independently weighted depth and pose priors."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

import torch


HERE = Path(__file__).resolve().parent

import bounds_refinement as _bounds
import correspondence_probe as _sem


ARMS = ("depth_strong_pose_weak", "depth_weak_pose_strong")


@dataclass(frozen=True)
class SplitSpec:
    bounded: bool
    depth_prior_factor: float
    pose_prior_factor: float


@dataclass(frozen=True)
class SplitCompactState:
    arm: str
    depth_prior_factor: float
    pose_prior_factor: float
    depth_raw: torch.Tensor
    pose_raw: torch.Tensor
    c2w: torch.Tensor
    status: str
    reason: str | None
    steps_completed: int


@dataclass(frozen=True)
class SplitControlResult:
    geometry: _sem.OptimizationResult
    state: SplitCompactState
    diagnostics: dict[str, Any]


def arm_spec(arm: str) -> SplitSpec:
    if arm == "depth_strong_pose_weak":
        return SplitSpec(True, 1.0, 0.01)
    if arm == "depth_weak_pose_strong":
        return SplitSpec(True, 0.01, 1.0)
    raise ValueError(f"arm must be one of {ARMS}")


def split_prior(
    coarse_delta: torch.Tensor,
    normalized_pose: torch.Tensor,
    depth_prior_factor: float,
    pose_prior_factor: float,
) -> torch.Tensor:
    """The frozen prior separated without changing its factor-one operation order."""
    depth_prior = (
        0.01 * coarse_delta.square().mean()
        + 0.01 * _sem._coarse_gradient_prior(coarse_delta)
    )
    pose_prior = 0.001 * normalized_pose.square().mean()
    if depth_prior_factor != 1.0:
        depth_prior = depth_prior_factor * depth_prior
    if pose_prior_factor != 1.0:
        pose_prior = pose_prior_factor * pose_prior
    return depth_prior + pose_prior


def _state(
    arm: str,
    depth_prior_factor: float,
    pose_prior_factor: float,
    depth_raw: torch.Tensor,
    pose_raw: torch.Tensor,
    c2w: torch.Tensor,
    status: str,
    reason: str | None,
    steps_completed: int,
) -> SplitCompactState:
    return SplitCompactState(
        arm=arm,
        depth_prior_factor=depth_prior_factor,
        pose_prior_factor=pose_prior_factor,
        depth_raw=depth_raw.detach().cpu().to(torch.float32).clone(),
        pose_raw=pose_raw.detach().cpu().to(torch.float32).clone(),
        c2w=c2w.detach().cpu().clone(),
        status=status,
        reason=reason,
        steps_completed=steps_completed,
    )


def _diagnostics(
    arm: str,
    depth_prior_factor: float,
    pose_prior_factor: float,
    depth_raw: torch.Tensor,
    pose_raw: torch.Tensor,
    full_delta: torch.Tensor,
    median_depth: torch.Tensor,
) -> dict[str, Any]:
    values = _bounds._diagnostics(
        "bounded", depth_raw, pose_raw, full_delta, median_depth,
    )
    values.pop("prior_factor", None)
    values.update({
        "arm": arm,
        "depth_prior_factor": depth_prior_factor,
        "pose_prior_factor": pose_prior_factor,
        "exploratory_development_only": True,
    })
    return values


def replay(
    native_depth: torch.Tensor,
    state: SplitCompactState,
) -> tuple[torch.Tensor, torch.Tensor]:
    depth_raw = state.depth_raw.to(device=native_depth.device, dtype=torch.float32)
    if state.status == "fallback":
        depth = _sem._batched_depth(native_depth).clone()
    else:
        depth, _, _ = _bounds.apply_control_depth_correction(
            native_depth.to(dtype=torch.float32), depth_raw, bounded=True,
        )
        depth = depth.to(dtype=native_depth.dtype)
    return depth, state.c2w.to(device=native_depth.device)


def refine_with_factors(
    depth: torch.Tensor,
    c2w: torch.Tensor,
    K: torch.Tensor,
    rgb: torch.Tensor,
    matches: _sem.MatchSet,
    arm: str,
    depth_prior_factor: float,
    pose_prior_factor: float,
    device: str | torch.device,
    steps: int = 80,
) -> SplitControlResult:
    """Run the bounded optimizer with independently specified prior weights."""
    if depth_prior_factor <= 0 or pose_prior_factor <= 0:
        raise ValueError("prior factors must be positive")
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
    if (
        images.ndim != 4
        or images.shape[0] != native_depth.shape[1]
        or images.shape[-2:] != native_depth.shape[-2:]
    ):
        raise ValueError("RGB must be [V,3,H,W] at native depth resolution")
    if torch.any(~torch.isfinite(native_depth)) or torch.any(native_depth <= 0):
        raise ValueError("native depth must be finite and positive")
    fixed_matches = matches.to(resolved)
    before = _sem.reprojection_error_pixels(
        native_depth, native_pose, intrinsics, fixed_matches,
    )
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

    def fallback(reason: str, completed: int) -> SplitControlResult:
        geometry = _sem._fallback(
            depth_input, pose_input, reason, started=started,
            reprojection_before=before, steps_completed=completed,
        )
        zero_depth = torch.zeros_like(depth_raw)
        zero_pose = torch.zeros_like(pose_raw)
        _, _, full_delta = _bounds.apply_control_depth_correction(
            native_depth, zero_depth, bounded=True,
        )
        return SplitControlResult(
            geometry,
            _state(
                arm, depth_prior_factor, pose_prior_factor, zero_depth, zero_pose,
                geometry.c2w, geometry.status, geometry.reason, completed,
            ),
            _diagnostics(
                arm, depth_prior_factor, pose_prior_factor, zero_depth, zero_pose,
                full_delta, median_depth,
            ),
        )

    if len(fixed_matches) < _sem.MIN_MATCHES:
        return fallback("low_match", 0)

    parameters = [depth_raw, pose_raw]
    optimizer = torch.optim.Adam(parameters, lr=_sem.OPTIMIZER_LR)
    completed = 0
    final_loss = None
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        corrected_depth, coarse_delta, _ = _bounds.apply_control_depth_correction(
            native_depth, depth_raw, bounded=True,
        )
        corrected_pose = _sem.apply_pose_correction(
            native_pose, pose_raw, median_depth=median_depth,
        )
        normalized_pose = torch.tanh(pose_raw)
        prior = split_prior(
            coarse_delta, normalized_pose, depth_prior_factor, pose_prior_factor,
        )
        match_loss, _ = _sem.correspondence_objective(
            corrected_depth, corrected_pose, intrinsics, fixed_matches,
            median_depth=median_depth, objective_kind="pixel",
        )
        loss = match_loss + prior
        if not torch.isfinite(loss):
            return fallback("numerical_nonfinite", completed)
        loss.backward()
        if any(
            parameter.grad is None or not torch.isfinite(parameter.grad).all()
            for parameter in parameters
        ):
            return fallback("numerical_nonfinite", completed)
        optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in parameters):
            return fallback("numerical_nonfinite", completed + 1)
        completed = step + 1
        final_loss = float(loss.detach().item())

    corrected_depth, _, full_delta = _bounds.apply_control_depth_correction(
        native_depth, depth_raw, bounded=True,
    )
    corrected_pose = _sem.apply_pose_correction(
        native_pose, pose_raw, median_depth=median_depth,
    )
    after = _sem.reprojection_error_pixels(
        corrected_depth, corrected_pose, intrinsics, fixed_matches,
    )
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
        arm, depth_prior_factor, pose_prior_factor, depth_raw, pose_raw,
        geometry.c2w, geometry.status, geometry.reason, completed,
    )
    return SplitControlResult(
        geometry,
        state,
        _diagnostics(
            arm, depth_prior_factor, pose_prior_factor, depth_raw, pose_raw,
            full_delta, median_depth,
        ),
    )


def refine_split(
    depth: torch.Tensor,
    c2w: torch.Tensor,
    K: torch.Tensor,
    rgb: torch.Tensor,
    matches: _sem.MatchSet,
    arm: str,
    device: str | torch.device,
    steps: int = 80,
) -> SplitControlResult:
    spec = arm_spec(arm)
    return refine_with_factors(
        depth, c2w, K, rgb, matches, arm,
        spec.depth_prior_factor, spec.pose_prior_factor, device, steps,
    )


__all__ = [
    "ARMS", "SplitSpec", "SplitCompactState", "SplitControlResult", "arm_spec",
    "split_prior", "refine_with_factors", "refine_split", "replay",
]
