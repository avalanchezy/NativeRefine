"""Frozen paper arms for correspondence-guided depth and pose refinement."""
from __future__ import annotations

import time

import torch
from torch.nn import functional as F


import correspondence_probe as _sem


ARMS = (
    "native",
    "pose_only",
    "depth_only",
    "joint",
    "shuffled_joint",
    "uncentered_joint",
)
UNCHANGED_ARMS = ("native", "depth_only", "joint", "shuffled_joint")
MatchSet = _sem.MatchSet
OptimizationResult = _sem.OptimizationResult


def apply_uncentered_depth_correction(
    native_depth: torch.Tensor,
    depth_raw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the frozen bounded log-depth field without either centering step."""
    depth = _sem._batched_depth(native_depth)
    coarse_delta = 0.175 * torch.tanh(depth_raw)
    batch, views, height, width = depth.shape
    full_delta = F.interpolate(
        coarse_delta.reshape(batch * views, 1, *coarse_delta.shape[-2:]),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).reshape(batch, views, height, width)
    return depth * torch.exp(full_delta), coarse_delta, full_delta


def _fallback(
    depth: torch.Tensor,
    c2w: torch.Tensor,
    reason: str,
    *,
    started: float,
    reprojection_before: float | None,
    steps_completed: int = 0,
) -> OptimizationResult:
    return OptimizationResult(
        depth_z=depth.clone(),
        c2w=c2w.clone(),
        status="fallback",
        reason=reason,
        steps_completed=steps_completed,
        reprojection_before=reprojection_before,
        reprojection_after=reprojection_before,
        final_loss=None,
        elapsed_seconds=time.perf_counter() - started,
    )


def _refine_new_arm(
    depth: torch.Tensor,
    c2w: torch.Tensor,
    K: torch.Tensor,
    rgb: torch.Tensor,
    matches: MatchSet,
    arm: str,
    device: str | torch.device,
    steps: int,
) -> OptimizationResult:
    started = time.perf_counter()
    depth_input = _sem._batched_depth(depth)
    pose_input = _sem._batched_poses(c2w)
    resolved = torch.device(device)
    native_depth = depth_input.to(resolved, dtype=torch.float32)
    native_pose = pose_input.to(resolved, dtype=torch.float32)
    intrinsics = _sem._view_intrinsics(K).to(resolved, dtype=torch.float32)
    images = rgb.to(resolved, dtype=torch.float32)
    if images.ndim != 4 or images.shape[0] != native_depth.shape[1]:
        raise ValueError("RGB must be [V,3,H,W] at native depth resolution")
    if images.shape[-2:] != native_depth.shape[-2:]:
        raise ValueError("RGB must be [V,3,H,W] at native depth resolution")
    if torch.any(~torch.isfinite(native_depth)) or torch.any(native_depth <= 0):
        raise ValueError("native depth must be finite and positive")
    fixed_matches = matches.to(resolved)
    before = _sem.reprojection_error_pixels(native_depth, native_pose, intrinsics, fixed_matches)
    if len(matches) < _sem.MIN_MATCHES:
        return _fallback(
            depth_input,
            pose_input,
            "low_match",
            started=started,
            reprojection_before=before,
        )

    median_depth = native_depth.median().detach()
    pose_raw = torch.zeros(
        native_depth.shape[1] - 1,
        6,
        device=resolved,
        requires_grad=True,
    )
    optimize_depth = arm == "uncentered_joint"
    parameters: list[torch.Tensor] = [pose_raw]
    depth_raw = None
    if optimize_depth:
        patch_height = native_depth.shape[-2] // _sem.PATCH_SIZE
        patch_width = native_depth.shape[-1] // _sem.PATCH_SIZE
        depth_raw = torch.zeros(
            1,
            native_depth.shape[1],
            patch_height,
            patch_width,
            device=resolved,
            requires_grad=True,
        )
        parameters.insert(0, depth_raw)
    optimizer = torch.optim.Adam(parameters, lr=_sem.OPTIMIZER_LR)
    final_loss = None
    completed = 0
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        if depth_raw is None:
            corrected_depth = native_depth
            depth_prior = native_depth.new_zeros(())
        else:
            corrected_depth, coarse_delta, _ = apply_uncentered_depth_correction(
                native_depth, depth_raw,
            )
            depth_prior = (
                0.01 * coarse_delta.square().mean()
                + 0.01 * _sem._coarse_gradient_prior(coarse_delta)
            )
        corrected_pose = _sem.apply_pose_correction(
            native_pose,
            pose_raw,
            median_depth=median_depth,
        )
        match_loss, _ = _sem.correspondence_objective(
            corrected_depth,
            corrected_pose,
            intrinsics,
            fixed_matches,
            median_depth=median_depth,
            objective_kind="pixel",
        )
        loss = match_loss + depth_prior + 0.001 * torch.tanh(pose_raw).square().mean()
        if not torch.isfinite(loss):
            return _fallback(
                depth_input,
                pose_input,
                "numerical_nonfinite",
                started=started,
                reprojection_before=before,
                steps_completed=completed,
            )
        loss.backward()
        if any(value.grad is None or not torch.isfinite(value.grad).all() for value in parameters):
            return _fallback(
                depth_input,
                pose_input,
                "numerical_nonfinite",
                started=started,
                reprojection_before=before,
                steps_completed=completed,
            )
        optimizer.step()
        if any(not torch.isfinite(value).all() for value in parameters):
            return _fallback(
                depth_input,
                pose_input,
                "numerical_nonfinite",
                started=started,
                reprojection_before=before,
                steps_completed=completed + 1,
            )
        completed = step + 1
        final_loss = float(loss.detach().item())

    corrected_depth = (
        native_depth
        if depth_raw is None
        else apply_uncentered_depth_correction(native_depth, depth_raw)[0]
    )
    corrected_pose = _sem.apply_pose_correction(
        native_pose,
        pose_raw,
        median_depth=median_depth,
    )
    after = _sem.reprojection_error_pixels(
        corrected_depth,
        corrected_pose,
        intrinsics,
        fixed_matches,
    )
    return OptimizationResult(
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


def refine(
    depth: torch.Tensor,
    c2w: torch.Tensor,
    K: torch.Tensor,
    rgb: torch.Tensor,
    matches: MatchSet,
    arm: str,
    device: str | torch.device,
    steps: int = 80,
) -> OptimizationResult:
    """Run one frozen paper arm without accepting any scoring supervision."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if arm in UNCHANGED_ARMS:
        return _sem.optimize_geometry(
            depth,
            c2w,
            K,
            rgb,
            matches,
            arm,
            device,
            steps,
            42,
            objective_kind="pixel",
        )
    return _refine_new_arm(depth, c2w, K, rgb, matches, arm, device, steps)
