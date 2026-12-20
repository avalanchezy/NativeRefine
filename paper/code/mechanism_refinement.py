"""NativeRefine R2 representation diagnostics, not a novel solver claim.

Frozen matches/K and native geometry are the only prediction inputs. Ray-relaxed
structure is optimized explicitly; it is neither marginalized nor emitted as
dense geometry. CUDA callers enable torch deterministic algorithms, as in R1.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent

import prior_split_refinement as _split

_bounds = _split._bounds
_sem = _split._sem
ARMS = ("joint", "pose_only", "ray_relaxed", "radial_joint")


@dataclass(frozen=True)
class MechanismState:
    arm: str
    depth_raw: torch.Tensor
    pose_raw: torch.Tensor
    nuisance_raw: torch.Tensor
    nuisance_index: torch.Tensor
    c2w: torch.Tensor
    status: str
    reason: str | None
    steps_completed: int


@dataclass(frozen=True)
class MechanismResult:
    geometry: _sem.OptimizationResult
    state: MechanismState
    diagnostics: dict[str, Any]


def replay(native_depth: torch.Tensor, state: MechanismState) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode persistent smooth depth only; preserve R1 scoring dtype/device."""
    if state.status == "fallback" or state.arm == "pose_only":
        depth = _sem._batched_depth(native_depth).clone()
    else:
        depth, _, _ = _bounds.apply_control_depth_correction(
            native_depth.to(dtype=torch.float32),
            state.depth_raw.to(device=native_depth.device, dtype=torch.float32),
            bounded=True,
        )
        depth = depth.to(dtype=native_depth.dtype)
    return depth, state.c2w.to(device=native_depth.device)


def _source_nuisance_index(matches: _sem.MatchSet) -> torch.Tensor:
    """Stable lexicographic (view,x,y) inverse map, shared across targets."""
    keys = torch.cat((matches.source_index.long()[:, None], matches.source_uv.long()), dim=1)
    return torch.unique(keys, dim=0, sorted=True, return_inverse=True)[1]


def _target_points(depth, c2w, intrinsics, matches, nuisance_log, nuisance_index):
    depth = _sem._batched_depth(depth)
    poses = _sem._batched_poses(c2w)
    k = _sem._view_intrinsics(intrinsics).to(device=depth.device, dtype=depth.dtype)
    source, target = matches.source_index.long(), matches.target_index.long()
    x, y = matches.source_uv.long().unbind(1)
    source_depth = depth[0, source, y, x] * torch.exp(nuisance_log[nuisance_index])
    homogeneous = torch.cat((matches.source_uv.to(depth.dtype), torch.ones_like(source_depth[:, None])), dim=1)
    rays = torch.linalg.solve(k[source], homogeneous.unsqueeze(-1)).squeeze(-1)
    source_to_target = torch.linalg.inv(poses[0, target]) @ poses[0, source]
    return (source_to_target[:, :3, :3] @ (rays * source_depth[:, None]).unsqueeze(-1)).squeeze(-1) + source_to_target[:, :3, 3]


def _project_points(points, intrinsics, matches):
    k = _sem._view_intrinsics(intrinsics).to(device=points.device, dtype=points.dtype)
    projected = (k[matches.target_index] @ points.unsqueeze(-1)).squeeze(-1)
    z = points[:, 2]
    safe_z = torch.where(z >= 0, z.clamp_min(1e-6), z.clamp_max(-1e-6))
    return projected[:, :2] / safe_z[:, None], z


def _pixel_loss(points, intrinsics, matches, median_depth, height, width):
    """Same normalized pixel Huber and cheirality as the frozen objective."""
    projected, z = _project_points(points, intrinsics, matches)
    coordinate_loss = F.huber_loss(
        projected / max(height, width), matches.target_uv.to(projected.dtype) / max(height, width),
        delta=.005, reduction="none",
    ).sum(dim=1)
    weight = matches.overlap.to(coordinate_loss.dtype)
    reprojection = (coordinate_loss * weight).sum() / weight.sum().clamp_min(1e-8)
    return reprojection + torch.relu(1e-4 - z / median_depth).square().mean()


def _sample_target_depth(depth, target_index, target_uv):
    """Fixed-coordinate indexed bilinear sampling, including image borders.

    Advanced-index backward has a deterministic CUDA implementation when
    torch.use_deterministic_algorithms(True); grid_sample backward does not.
    Correspondence cache guarantees in-image target coordinates.
    """
    depth = _sem._batched_depth(depth)
    height, width = depth.shape[-2:]
    x, y = target_uv.to(device=depth.device, dtype=depth.dtype).unbind(1)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp_max(width - 1), (y0 + 1).clamp_max(height - 1)
    wx, wy = x - x0, y - y0
    view = target_index.long()
    return (
        (1 - wx) * (1 - wy) * depth[0, view, y0, x0]
        + wx * (1 - wy) * depth[0, view, y0, x1]
        + (1 - wx) * wy * depth[0, view, y1, x0]
        + wx * wy * depth[0, view, y1, x1]
    )


def _radial_loss(target_z, matched_depth, overlap):
    residual = target_z.clamp_min(1e-6).log() - matched_depth.log()
    robust = F.huber_loss(residual, torch.zeros_like(residual), delta=.1, reduction="none")
    weight = overlap.to(robust.dtype)
    return (robust * weight).sum() / weight.sum().clamp_min(1e-8)


def _state(arm, depth_raw, pose_raw, nuisance_raw, nuisance_index, geometry):
    return MechanismState(
        arm, depth_raw.detach().cpu().float().clone(), pose_raw.detach().cpu().float().clone(),
        nuisance_raw.detach().cpu().float().clone(), nuisance_index.detach().cpu().long().clone(),
        geometry.c2w.detach().cpu().clone(), geometry.status, geometry.reason, geometry.steps_completed,
    )


@torch.no_grad()
def _diagnostics(arm, depth_raw, pose_raw, nuisance_raw, full_delta, median_depth,
                 emitted, latent, radial=None):
    values = _split._diagnostics(arm, 1., .01, depth_raw, pose_raw, full_delta, median_depth)
    ell = .7 * nuisance_raw.tanh()
    values.update({
        "emitted_reprojection_after_pixels": emitted,
        "latent_reprojection_after_pixels": latent,
        "nuisance_unique_source_count": nuisance_raw.numel(),
        "nuisance_log_delta_mean_abs": float(ell.abs().mean().item()) if ell.numel() else 0.,
        "nuisance_log_delta_max_abs": float(ell.abs().max().item()) if ell.numel() else 0.,
        "nuisance_log_delta_rms": float(ell.square().mean().sqrt().item()) if ell.numel() else 0.,
        "nuisance_saturation_fraction": float((nuisance_raw.tanh().abs() >= .95).float().mean().item()) if ell.numel() else 0.,
        "radial_huber_after": radial,
        "nuisance_emitted": False,
        "diagnostic_not_novel_solver": True,
    })
    return values


def refine_mechanism(depth, c2w, K, rgb, matches, arm, device, steps=80) -> MechanismResult:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if arm == "joint":
        control = _split.refine_split(depth, c2w, K, rgb, matches, "depth_strong_pose_weak", device, steps)
        empty = torch.empty(0)
        state = _state(arm, control.state.depth_raw, control.state.pose_raw, empty, empty.long(), control.geometry)
        diagnostics = dict(control.diagnostics)
        diagnostics.update({"arm": arm, "emitted_reprojection_after_pixels": control.geometry.reprojection_after,
                            "latent_reprojection_after_pixels": control.geometry.reprojection_after,
                            "nuisance_unique_source_count": 0, "nuisance_log_delta_mean_abs": 0.,
                            "nuisance_log_delta_max_abs": 0., "nuisance_log_delta_rms": 0.,
                            "nuisance_saturation_fraction": 0., "radial_huber_after": None,
                            "nuisance_emitted": False, "diagnostic_not_novel_solver": True})
        return MechanismResult(control.geometry, state, diagnostics)

    started = time.perf_counter()
    depth_input, pose_input = _sem._batched_depth(depth), _sem._batched_poses(c2w)
    resolved = torch.device(device)
    native_depth = depth_input.to(resolved, dtype=torch.float32)
    native_pose = pose_input.to(resolved, dtype=torch.float32)
    intrinsics = _sem._view_intrinsics(K).to(resolved, dtype=torch.float32)
    if rgb.ndim != 4 or rgb.shape[0] != native_depth.shape[1] or rgb.shape[-2:] != native_depth.shape[-2:]:
        raise ValueError("RGB must be [V,3,H,W] at native depth resolution")
    if torch.any(~torch.isfinite(native_depth)) or torch.any(native_depth <= 0):
        raise ValueError("native depth must be finite and positive")
    fixed = matches.to(resolved)
    before = _sem.reprojection_error_pixels(native_depth, native_pose, intrinsics, fixed)
    median = native_depth.median().detach()
    depth_raw = torch.zeros(1, native_depth.shape[1], native_depth.shape[-2] // _sem.PATCH_SIZE,
                            native_depth.shape[-1] // _sem.PATCH_SIZE, device=resolved,
                            requires_grad=arm != "pose_only")
    pose_raw = torch.zeros(native_depth.shape[1] - 1, 6, device=resolved, requires_grad=True)
    nuisance_index = _source_nuisance_index(fixed) if arm == "ray_relaxed" else torch.empty(0, dtype=torch.long, device=resolved)
    nuisance_count = int(nuisance_index.max().item()) + 1 if nuisance_index.numel() else 0
    nuisance_raw = torch.zeros(nuisance_count, device=resolved, requires_grad=arm == "ray_relaxed")

    def fallback(reason, completed):
        geometry = _sem._fallback(depth_input, pose_input, reason, started=started,
                                  reprojection_before=before, steps_completed=completed)
        zd, zp, zn = torch.zeros_like(depth_raw), torch.zeros_like(pose_raw), torch.zeros_like(nuisance_raw)
        _, _, full_delta = _bounds.apply_control_depth_correction(native_depth, zd, bounded=True)
        return MechanismResult(geometry, _state(arm, zd, zp, zn, nuisance_index, geometry),
                               _diagnostics(arm, zd, zp, zn, full_delta, median, before, before))

    if len(fixed) < _sem.MIN_MATCHES:
        return fallback("low_match", 0)

    parameters = [pose_raw] if arm == "pose_only" else [depth_raw, pose_raw]
    if arm == "ray_relaxed":
        parameters.append(nuisance_raw)
    optimizer = torch.optim.Adam(parameters, lr=_sem.OPTIMIZER_LR)
    completed, final_loss = 0, None
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        corrected_depth, coarse_delta, _ = _bounds.apply_control_depth_correction(native_depth, depth_raw, bounded=True)
        corrected_pose = _sem.apply_pose_correction(native_pose, pose_raw, median_depth=median)
        prior = _split.split_prior(coarse_delta, pose_raw.tanh(), 1., .01)
        if arm == "ray_relaxed":
            ell = .7 * nuisance_raw.tanh()
            points = _target_points(corrected_depth, corrected_pose, intrinsics, fixed, ell, nuisance_index)
            match_loss = _pixel_loss(points, intrinsics, fixed, median, *native_depth.shape[-2:])
            prior = prior + 1e-4 * ell.square().mean()
        else:
            match_loss, _ = _sem.correspondence_objective(corrected_depth, corrected_pose, intrinsics, fixed,
                                                          median_depth=median, objective_kind="pixel")
        loss = match_loss + prior
        if arm == "radial_joint":
            points = _sem.target_camera_points(corrected_depth, corrected_pose, intrinsics, fixed)
            target_depth = _sample_target_depth(corrected_depth, fixed.target_index, fixed.target_uv)
            loss = loss + .001 * _radial_loss(points[:, 2], target_depth, fixed.overlap)
        if not torch.isfinite(loss):
            return fallback("numerical_nonfinite", completed)
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
            return fallback("numerical_nonfinite", completed)
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in parameters):
            return fallback("numerical_nonfinite", completed + 1)
        completed, final_loss = step + 1, float(loss.detach().item())

    with torch.no_grad():
        corrected_depth, _, full_delta = _bounds.apply_control_depth_correction(native_depth, depth_raw, bounded=True)
        corrected_pose = _sem.apply_pose_correction(native_pose, pose_raw, median_depth=median)
        after = _sem.reprojection_error_pixels(corrected_depth, corrected_pose, intrinsics, fixed)
        latent = after
        if arm == "ray_relaxed":
            points = _target_points(corrected_depth, corrected_pose, intrinsics, fixed, .7 * nuisance_raw.tanh(), nuisance_index)
            projected, _ = _project_points(points, intrinsics, fixed)
            error = torch.linalg.norm(projected - fixed.target_uv, dim=1)
            latent = float(((error * fixed.overlap).sum() / fixed.overlap.sum()).item())
        radial = None
        if arm == "radial_joint":
            points = _sem.target_camera_points(corrected_depth, corrected_pose, intrinsics, fixed)
            target_depth = _sample_target_depth(corrected_depth, fixed.target_index, fixed.target_uv)
            radial = float(_radial_loss(points[:, 2], target_depth, fixed.overlap).item())
        geometry = _sem.OptimizationResult(
            depth_z=depth_input.clone() if arm == "pose_only" else corrected_depth.to(depth.device, dtype=depth.dtype),
            c2w=corrected_pose.to(c2w.device, dtype=c2w.dtype), status="complete", reason=None,
            steps_completed=completed, reprojection_before=before, reprojection_after=after,
            final_loss=final_loss, elapsed_seconds=time.perf_counter() - started,
        )
        return MechanismResult(geometry, _state(arm, depth_raw, pose_raw, nuisance_raw, nuisance_index, geometry),
                               _diagnostics(arm, depth_raw, pose_raw, nuisance_raw, full_delta, median, after, latent, radial))


__all__ = ["ARMS", "MechanismState", "MechanismResult", "refine_mechanism", "replay"]
