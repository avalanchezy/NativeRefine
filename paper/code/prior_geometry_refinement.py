"""Four fixed prior-family diagnostics; neither a new solver nor BA equivalence.

The BA center-prior component is compared under directed-match/pixel
normalization only. NativeRefine retains weighted coordinate Huber, source rays,
bounded SE3/depth decoders, and Adam. Nuisance depth is never emitted as dense D.
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

import mechanism_refinement as _parent
from mechanism_refinement import MechanismResult, MechanismState, replay

_split = _parent._split
_bounds = _parent._bounds
_sem = _parent._sem
_source_nuisance_index = _parent._source_nuisance_index
_target_points = _parent._target_points
_project_points = _parent._project_points
_pixel_loss = _parent._pixel_loss
ARMS = ("joint_free_rotation", "ray_free_rotation", "ray_center_anchor", "ray_center_soft_structure")


def component_pose_mask(matches, view_count, device):
    """Anchor the smallest view in each undirected match component, even isolates."""
    neighbors = [set() for _ in range(view_count)]
    for source, target in zip(matches.source_index.detach().cpu().tolist(), matches.target_index.detach().cpu().tolist()):
        neighbors[source].add(target)
        neighbors[target].add(source)
    components, seen = [], set()
    for view in range(view_count):
        if view in seen:
            continue
        pending, component = [view], []
        seen.add(view)
        while pending:
            current = pending.pop()
            component.append(current)
            for neighbor in sorted(neighbors[current]):
                if neighbor not in seen:
                    seen.add(neighbor)
                    pending.append(neighbor)
        components.append(sorted(component))
    mask = torch.ones(view_count - 1, 1, device=device)
    for component in components:
        if component[0] > 0:
            mask[component[0] - 1] = 0.
    return mask, components


def translation_pose_prior(pose_raw: torch.Tensor) -> torch.Tensor:
    """Remove rotation without doubling the retained translation prior weight."""
    return 1e-5 * pose_raw.tanh()[:, 3:].square().sum() / pose_raw.numel()


def ba_center_sigma(native_depth: torch.Tensor) -> float:
    """Exactly BA's numpy float64 median, including even-length averaging."""
    depth64 = native_depth.detach().cpu().to(torch.float64).numpy()
    return .02 * float(np.median(depth64))


def center_pose_prior(current_c2w, native_c2w, *, sigma, match_count, image_scale):
    """Current decoded C2W centers, excluding the fixed first camera."""
    current = _sem._batched_poses(current_c2w)
    native = _sem._batched_poses(native_c2w)
    movement = current[:, 1:, :3, 3] - native[:, 1:, :3, 3]
    return .5 / (match_count * image_scale**2) * (movement / sigma).square().sum()


def nuisance_prior(nuisance_raw: torch.Tensor, arm: str) -> torch.Tensor:
    if arm == "joint_free_rotation":
        return nuisance_raw.sum() * 0.
    weight = 1e-6 if arm == "ray_center_soft_structure" else 1e-4
    return weight * (.7 * nuisance_raw.tanh()).square().mean()


def _prior_components(arm, coarse, pose_raw, nuisance_raw, current_pose, native_pose,
                      sigma, match_count, image_scale):
    depth_prior = .01 * coarse.square().mean() + .01 * _sem._coarse_gradient_prior(coarse)
    if arm in ("joint_free_rotation", "ray_free_rotation"):
        pose_prior = translation_pose_prior(pose_raw)
    else:
        pose_prior = center_pose_prior(current_pose, native_pose, sigma=sigma,
                                       match_count=match_count, image_scale=image_scale)
    return depth_prior, pose_prior, nuisance_prior(nuisance_raw, arm)


@torch.no_grad()
def _diagnostics(arm, depth_raw, pose_raw, nuisance_raw, full_delta, median,
                 native_pose, current_pose, sigma, match_count, image_scale,
                 components, emitted, latent, graph_components):
    values = _parent._diagnostics(arm, depth_raw, pose_raw, nuisance_raw, full_delta,
                                   median, emitted, latent)
    # The inherited factor refers to a removed full-pose prior and is misleading.
    values.pop("pose_prior_factor", None)
    movement = torch.linalg.norm(current_pose[:, 1:, :3, 3] - native_pose[:, 1:, :3, 3], dim=-1)
    depth_prior, pose_prior, eta_prior = components
    center_arm = arm in ("ray_center_anchor", "ray_center_soft_structure")
    values.update({
        "pose_prior_kind": "normalized_current_camera_centers" if center_arm else "translation_only_retained_6d_denominator",
        "direct_rotation_prior": False,
        "persistent_depth_prior_contribution": float(depth_prior.item()),
        "pose_prior_contribution": float(pose_prior.item()),
        "nuisance_prior_contribution": float(eta_prior.item()),
        "prior_contributions_at": "returned_state",
        "nuisance_prior_weight": 0. if arm == "joint_free_rotation" else (1e-6 if arm == "ray_center_soft_structure" else 1e-4),
        "center_sigma": sigma,
        "center_sigma_convention": "0.02*np.median(native_depth_float64)",
        "decoder_median_depth": float(median.item()),
        "match_count": match_count,
        "image_scale": image_scale,
        "center_prior_normalization": .5/(match_count*image_scale**2) if match_count else None,
        "center_movement_mean": float(movement.mean().item()) if movement.numel() else 0.,
        "center_movement_max": float(movement.max().item()) if movement.numel() else 0.,
        "center_movement_rms": float(movement.square().mean().sqrt().item()) if movement.numel() else 0.,
        "full_objective_ba_equivalent": False,
        "components": graph_components,
        "component_anchor_views": [component[0] for component in graph_components],
        "disconnected_prior_comparison": len(graph_components) > 1,
        "gauge_convention": "first_native_pose_per_match_component",
    })
    return values


def refine_mechanism(depth, c2w, K, rgb, matches, arm, device, steps=320) -> MechanismResult:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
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
    pose_mask, graph_components = component_pose_mask(fixed, native_depth.shape[1], resolved)
    before = _sem.reprojection_error_pixels(native_depth, native_pose, intrinsics, fixed)
    # Do not change the original decoder scale while matching BA's sigma rule.
    median = native_depth.median().detach()
    sigma = ba_center_sigma(depth_input)
    image_scale = max(native_depth.shape[-2:])
    is_ray = arm != "joint_free_rotation"
    depth_raw = torch.zeros(1, native_depth.shape[1], native_depth.shape[-2] // _sem.PATCH_SIZE,
                            native_depth.shape[-1] // _sem.PATCH_SIZE, device=resolved, requires_grad=True)
    pose_raw = torch.zeros(native_depth.shape[1] - 1, 6, device=resolved, requires_grad=True)
    nuisance_index = _source_nuisance_index(fixed) if is_ray else torch.empty(0, dtype=torch.long, device=resolved)
    nuisance_count = int(nuisance_index.max().item()) + 1 if nuisance_index.numel() else 0
    nuisance_raw = torch.zeros(nuisance_count, device=resolved, requires_grad=is_ray)

    def fallback(reason, completed):
        geometry = _sem._fallback(depth_input, pose_input, reason, started=started,
                                  reprojection_before=before, steps_completed=completed)
        zd, zp, zn = torch.zeros_like(depth_raw), torch.zeros_like(pose_raw), torch.zeros_like(nuisance_raw)
        _, _, full_delta = _bounds.apply_control_depth_correction(native_depth, zd, bounded=True)
        zero = native_depth.new_zeros(())
        diagnostics = _diagnostics(arm, zd, zp, zn, full_delta, median, native_pose, native_pose,
                                   sigma, len(fixed), image_scale, (zero, zero, zero), before, before, graph_components)
        return MechanismResult(geometry, _parent._state(arm, zd, zp, zn, nuisance_index, geometry), diagnostics)

    if len(fixed) < _sem.MIN_MATCHES:
        return fallback("low_match", 0)

    parameters = [depth_raw, pose_raw] + ([nuisance_raw] if is_ray else [])
    optimizer = torch.optim.Adam(parameters, lr=_sem.OPTIMIZER_LR)
    completed, final_loss = 0, None
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        corrected_depth, coarse, _ = _bounds.apply_control_depth_correction(native_depth, depth_raw, bounded=True)
        effective_pose_raw = pose_raw * pose_mask
        corrected_pose = _sem.apply_pose_correction(native_pose, effective_pose_raw, median_depth=median)
        components = _prior_components(arm, coarse, effective_pose_raw, nuisance_raw, corrected_pose,
                                        native_pose, sigma, len(fixed), image_scale)
        if is_ray:
            points = _target_points(corrected_depth, corrected_pose, intrinsics, fixed,
                                     .7*nuisance_raw.tanh(), nuisance_index)
            match_loss = _pixel_loss(points, intrinsics, fixed, median, *native_depth.shape[-2:])
        else:
            match_loss, _ = _sem.correspondence_objective(corrected_depth, corrected_pose, intrinsics,
                                                           fixed, median_depth=median, objective_kind="pixel")
        loss = match_loss + sum(components)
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
        corrected_depth, coarse, full_delta = _bounds.apply_control_depth_correction(native_depth, depth_raw, bounded=True)
        effective_pose_raw = pose_raw * pose_mask
        corrected_pose = _sem.apply_pose_correction(native_pose, effective_pose_raw, median_depth=median)
        after = _sem.reprojection_error_pixels(corrected_depth, corrected_pose, intrinsics, fixed)
        latent = after
        if is_ray:
            points = _target_points(corrected_depth, corrected_pose, intrinsics, fixed,
                                     .7*nuisance_raw.tanh(), nuisance_index)
            projected, _ = _project_points(points, intrinsics, fixed)
            error = torch.linalg.norm(projected - fixed.target_uv, dim=1)
            latent = float(((error * fixed.overlap).sum() / fixed.overlap.sum()).item())
        components = _prior_components(arm, coarse, effective_pose_raw, nuisance_raw, corrected_pose,
                                        native_pose, sigma, len(fixed), image_scale)
        geometry = _sem.OptimizationResult(
            depth_z=corrected_depth.to(depth.device, dtype=depth.dtype),
            c2w=corrected_pose.to(c2w.device, dtype=c2w.dtype), status="complete", reason=None,
            steps_completed=completed, reprojection_before=before, reprojection_after=after,
            final_loss=final_loss, elapsed_seconds=time.perf_counter() - started,
        )
        diagnostics = _diagnostics(arm, depth_raw, pose_raw, nuisance_raw, full_delta, median,
                                   native_pose, corrected_pose, sigma, len(fixed), image_scale,
                                   components, after, latent, graph_components)
        return MechanismResult(geometry, _parent._state(arm, depth_raw, pose_raw, nuisance_raw, nuisance_index, geometry), diagnostics)


__all__ = ["ARMS", "MechanismState", "MechanismResult", "refine_mechanism", "replay"]
