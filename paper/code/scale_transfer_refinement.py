"""Component-centered ray nuisance crossed with fixed-pose smooth dense refit.

This is a finite diagnostic, not a new solver or complete gauge removal. In
particular, globally centered persistent depth can retain component-scale modes.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent

import prior_geometry_refinement as _prior

_parent = _prior._parent
_sem = _prior._sem
_split = _prior._split
_bounds = _prior._bounds
MechanismResult = _parent.MechanismResult
MechanismState = _parent.MechanismState
replay = _parent.replay
ARMS = ("soft_joint", "soft_transfer", "centered_joint", "centered_transfer")
REFIT_STEPS = 80


def _unique_sources(matches):
    keys = torch.cat((matches.source_index.long()[:, None], matches.source_uv.long()), dim=1)
    return torch.unique(keys, dim=0, sorted=True)


def nuisance_component_index(matches, components):
    """Component IDs in exactly the parent's lexicographic unique-source order."""
    view_components = torch.empty(sum(map(len, components)), dtype=torch.long, device=matches.source_index.device)
    for index, views in enumerate(components):
        view_components[views] = index
    return view_components[_unique_sources(matches)[:, 0]]


def decode_nuisance(raw, component_index, *, centered, _groups=None):
    q = raw.tanh()
    if not centered:
        return .7 * q
    groups = _groups if _groups is not None else tuple(component_index == i for i in torch.unique(component_index).tolist())
    ell = q * 0.
    for mask in groups:
        values = q[mask]
        mean = values.mean()
        ell[mask] = .7 * (values - mean) / (1 + mean.abs())
    return ell


def _depth_prior(coarse):
    return .01 * coarse.square().mean() + .01 * _sem._coarse_gradient_prior(coarse)


def _ell_diagnostics(raw, ell):
    return {
        "nuisance_log_delta_mean_abs": float(ell.abs().mean().item()) if ell.numel() else 0.,
        "nuisance_log_delta_max_abs": float(ell.abs().max().item()) if ell.numel() else 0.,
        "nuisance_log_delta_rms": float(ell.square().mean().sqrt().item()) if ell.numel() else 0.,
        "nuisance_saturation_fraction": float((ell.abs() >= .7*.95).float().mean().item()) if ell.numel() else 0.,
        "nuisance_raw_saturation_fraction": float((raw.tanh().abs() >= .95).float().mean().item()) if raw.numel() else 0.,
        "nuisance_saturation_convention": "decoded_abs_ell_at_least_0.95_times_0.7",
    }


def _centered_stage1(depth, c2w, K, rgb, matches, device, steps):
    started = time.perf_counter()
    depth_input, pose_input = _sem._batched_depth(depth), _sem._batched_poses(c2w)
    resolved = torch.device(device)
    native_depth, native_pose = depth_input.to(resolved, dtype=torch.float32), pose_input.to(resolved, dtype=torch.float32)
    intrinsics = _sem._view_intrinsics(K).to(resolved, dtype=torch.float32)
    if rgb.ndim != 4 or rgb.shape[0] != native_depth.shape[1] or rgb.shape[-2:] != native_depth.shape[-2:]:
        raise ValueError("RGB must be [V,3,H,W] at native depth resolution")
    if torch.any(~torch.isfinite(native_depth)) or torch.any(native_depth <= 0):
        raise ValueError("native depth must be finite and positive")
    fixed = matches.to(resolved)
    pose_mask, graph = _prior.component_pose_mask(fixed, native_depth.shape[1], resolved)
    nuisance_index = _parent._source_nuisance_index(fixed)
    assignment = nuisance_component_index(fixed, graph)
    # Cache groups outside the optimization loop; no per-step host synchronization.
    groups = tuple(assignment == i for i in torch.unique(assignment).tolist())
    before = _sem.reprojection_error_pixels(native_depth, native_pose, intrinsics, fixed)
    median, sigma = native_depth.median().detach(), _prior.ba_center_sigma(depth_input)
    image_scale = max(native_depth.shape[-2:])
    depth_raw = torch.zeros(1, native_depth.shape[1], native_depth.shape[-2]//_sem.PATCH_SIZE,
                            native_depth.shape[-1]//_sem.PATCH_SIZE, device=resolved, requires_grad=True)
    pose_raw = torch.zeros(native_depth.shape[1]-1, 6, device=resolved, requires_grad=True)
    nuisance_raw = torch.zeros(assignment.numel(), device=resolved, requires_grad=True)

    def make_result(geometry, dr, pr, nr, full_delta, current_pose, prior_values, emitted, latent):
        diagnostics = _prior._diagnostics("ray_center_soft_structure", dr, pr, nr, full_delta,
            median, native_pose, current_pose, sigma, len(fixed), image_scale, prior_values, emitted, latent, graph)
        ell = decode_nuisance(nr, assignment, centered=True, _groups=groups)
        diagnostics.update(_ell_diagnostics(nr, ell))
        return MechanismResult(geometry, _parent._state("centered_joint", dr, pr, nr, nuisance_index, geometry), diagnostics)

    def fallback(reason, completed):
        geometry = _sem._fallback(depth_input, pose_input, reason, started=started,
                                  reprojection_before=before, steps_completed=completed)
        zd, zp, zn = torch.zeros_like(depth_raw), torch.zeros_like(pose_raw), torch.zeros_like(nuisance_raw)
        _, _, delta = _bounds.apply_control_depth_correction(native_depth, zd, bounded=True)
        zero = native_depth.new_zeros(())
        return make_result(geometry, zd, zp, zn, delta, native_pose, (zero, zero, zero), before, before)

    if len(fixed) < _sem.MIN_MATCHES:
        return fallback("low_match", 0)
    parameters = [depth_raw, pose_raw, nuisance_raw]
    optimizer = torch.optim.Adam(parameters, lr=_sem.OPTIMIZER_LR)
    completed, final_loss = 0, None
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        corrected_depth, coarse, _ = _bounds.apply_control_depth_correction(native_depth, depth_raw, bounded=True)
        corrected_pose = _sem.apply_pose_correction(native_pose, pose_raw*pose_mask, median_depth=median)
        ell = decode_nuisance(nuisance_raw, assignment, centered=True, _groups=groups)
        points = _parent._target_points(corrected_depth, corrected_pose, intrinsics, fixed, ell, nuisance_index)
        match_loss = _parent._pixel_loss(points, intrinsics, fixed, median, *native_depth.shape[-2:])
        priors = (_depth_prior(coarse), _prior.center_pose_prior(corrected_pose, native_pose,
                    sigma=sigma, match_count=len(fixed), image_scale=image_scale), 1e-6*ell.square().mean())
        loss = match_loss + sum(priors)
        if not torch.isfinite(loss):
            return fallback("numerical_nonfinite", completed)
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in parameters):
            return fallback("numerical_nonfinite", completed)
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in parameters):
            return fallback("numerical_nonfinite", completed+1)
        completed, final_loss = step+1, float(loss.detach().item())
    with torch.no_grad():
        corrected_depth, coarse, delta = _bounds.apply_control_depth_correction(native_depth, depth_raw, bounded=True)
        corrected_pose = _sem.apply_pose_correction(native_pose, pose_raw*pose_mask, median_depth=median)
        ell = decode_nuisance(nuisance_raw, assignment, centered=True, _groups=groups)
        after = _sem.reprojection_error_pixels(corrected_depth, corrected_pose, intrinsics, fixed)
        points = _parent._target_points(corrected_depth, corrected_pose, intrinsics, fixed, ell, nuisance_index)
        projected, _ = _parent._project_points(points, intrinsics, fixed)
        error = torch.linalg.norm(projected-fixed.target_uv, dim=1)
        latent = float(((error*fixed.overlap).sum()/fixed.overlap.sum()).item())
        priors = (_depth_prior(coarse), _prior.center_pose_prior(corrected_pose, native_pose,
                    sigma=sigma, match_count=len(fixed), image_scale=image_scale), 1e-6*ell.square().mean())
        geometry = _sem.OptimizationResult(corrected_depth.to(depth.device, dtype=depth.dtype),
            corrected_pose.to(c2w.device, dtype=c2w.dtype), "complete", None, completed, before, after,
            final_loss, time.perf_counter()-started)
        return make_result(geometry, depth_raw, pose_raw, nuisance_raw, delta, corrected_pose, priors, after, latent)


@torch.no_grad()
def _annotate_stage1(result, depth, K, matches, arm, device, steps):
    native = _sem._batched_depth(depth).to(device, dtype=torch.float32)
    fixed = matches.to(device)
    state = result.state
    graph = result.diagnostics["components"]
    assignment = nuisance_component_index(fixed, graph)
    raw = state.nuisance_raw.to(device)
    ell = decode_nuisance(raw, assignment, centered=arm.startswith("centered"))
    _, _, delta = _bounds.apply_control_depth_correction(native, state.depth_raw.to(device), bounded=True)
    keys = _unique_sources(fixed)
    sampled_delta = delta[0,keys[:,0],keys[:,2],keys[:,1]]
    records = []
    for index, views in enumerate(graph):
        mask = assignment == index
        count = int(mask.sum().item())
        combined = float((sampled_delta[mask]+ell[mask]).mean().item()) if count else None
        records.append({"component_index": index, "views": views, "unique_source_count": count,
            "ell_mean": float(ell[mask].mean().item()) if count else None,
            "ell_max_abs": float(ell[mask].abs().max().item()) if count else None,
            "combined_delta_ell_mean_stage1": combined, "combined_delta_ell_mean_final": combined})
    diagnostics = dict(result.diagnostics)
    diagnostics.update(_ell_diagnostics(raw, ell))
    emitted_loss = latent_loss = None
    if result.geometry.status == "complete":
        current_depth = result.geometry.depth_z.to(device, dtype=torch.float32)
        current_pose = result.geometry.c2w.to(device, dtype=torch.float32)
        intrinsics = _sem._view_intrinsics(K).to(device, dtype=torch.float32)
        emitted_loss = float(_sem.correspondence_objective(current_depth, current_pose, intrinsics,
            fixed, median_depth=native.median(), objective_kind="pixel")[0].item())
        points = _parent._target_points(current_depth, current_pose, intrinsics, fixed, ell, state.nuisance_index.to(device))
        latent_loss = float(_parent._pixel_loss(points, intrinsics, fixed, native.median(), *native.shape[-2:]).item())
    diagnostics.update({"arm": arm, "nuisance_centered": arm.startswith("centered"),
        "per_component_nuisance": records, "nuisance_state": "stage1", "latent_reprojection_state": "stage1",
        "stage1_steps_requested": steps, "stage1_steps_completed": result.geometry.steps_completed,
        "refit_steps_requested": REFIT_STEPS if arm.endswith("transfer") else 0, "refit_steps_completed": 0,
        "stage1_emitted_reprojection_after_pixels": result.geometry.reprojection_after,
        "stage1_latent_reprojection_after_pixels": diagnostics["latent_reprojection_after_pixels"],
        "final_emitted_reprojection_after_pixels": result.geometry.reprojection_after,
        "stage1_emitted_match_loss": emitted_loss, "stage1_latent_match_loss": latent_loss,
        "final_emitted_match_loss": emitted_loss,
        "stage1_persistent_depth_prior_contribution": diagnostics["persistent_depth_prior_contribution"],
        "stage1_pose_prior_contribution": diagnostics["pose_prior_contribution"],
        "stage1_nuisance_prior_contribution": diagnostics["nuisance_prior_contribution"],
        "transfer_pose_exact": True, "fallback_stage": "stage1" if result.geometry.status == "fallback" else None,
        "jointly_optimized_after_refit": False,
        "centering_is_complete_gauge_removal": False})
    return MechanismResult(result.geometry, replace(state, arm=arm), diagnostics)


def refit_depth(depth, c2w, K, rgb, matches, *, stage1, arm, device):
    """80 updates of depth only; stage1 is a completed, annotated joint result."""
    started = time.perf_counter()
    native = _sem._batched_depth(depth).to(device, dtype=torch.float32)
    pose = stage1.geometry.c2w.detach().to(device, dtype=torch.float32)
    intrinsics = _sem._view_intrinsics(K).to(device, dtype=torch.float32)
    fixed = matches.to(device)
    median = native.median().detach()
    raw = stage1.state.depth_raw.to(device).detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([raw], lr=_sem.OPTIMIZER_LR)
    completed, final_loss = 0, None

    def fallback():
        geometry = _sem._fallback(_sem._batched_depth(depth), _sem._batched_poses(c2w), "numerical_nonfinite",
            started=started, reprojection_before=stage1.geometry.reprojection_before,
            steps_completed=stage1.geometry.steps_completed+completed)
        geometry = replace(geometry, elapsed_seconds=geometry.elapsed_seconds+stage1.geometry.elapsed_seconds)
        state = _parent._state(arm, torch.zeros_like(raw), torch.zeros_like(stage1.state.pose_raw),
            torch.zeros_like(stage1.state.nuisance_raw), stage1.state.nuisance_index, geometry)
        diagnostics = dict(stage1.diagnostics)
        _, _, native_delta = _bounds.apply_control_depth_correction(native, state.depth_raw.to(device), bounded=True)
        native_diagnostics = _bounds._diagnostics("bounded", state.depth_raw.to(device), state.pose_raw.to(device), native_delta, median)
        diagnostics.update({key: value for key, value in native_diagnostics.items() if key.startswith(("depth_", "pose_", "rotation_", "translation_"))})
        diagnostics.update({"arm": arm, "fallback_stage": "refit", "refit_steps_requested": REFIT_STEPS,
            "refit_steps_completed": completed, "transfer_pose_exact": torch.equal(geometry.c2w, stage1.geometry.c2w),
            "emitted_reprojection_after_pixels": geometry.reprojection_after,
            "final_emitted_reprojection_after_pixels": geometry.reprojection_after,
            "final_emitted_match_loss": None, "persistent_depth_prior_contribution": 0.,
            "pose_prior_contribution": 0., "nuisance_prior_contribution": 0.,
            "center_movement_mean": 0., "center_movement_max": 0., "center_movement_rms": 0.,
            "prior_contributions_at": "native_refit_fallback", "final_nuisance_state": "zero_native_fallback"})
        diagnostics["per_component_nuisance"] = [dict(r, combined_delta_ell_mean_final=0. if r["unique_source_count"] else None) for r in diagnostics["per_component_nuisance"]]
        return MechanismResult(geometry, state, diagnostics)

    for step in range(REFIT_STEPS):
        optimizer.zero_grad(set_to_none=True)
        corrected_depth, coarse, _ = _bounds.apply_control_depth_correction(native, raw, bounded=True)
        match_loss, _ = _sem.correspondence_objective(corrected_depth, pose, intrinsics, fixed,
                                                     median_depth=median, objective_kind="pixel")
        loss = match_loss + _depth_prior(coarse)
        if not torch.isfinite(loss):
            return fallback()
        loss.backward()
        if raw.grad is None or not torch.isfinite(raw.grad).all():
            return fallback()
        optimizer.step()
        completed = step+1
        if not torch.isfinite(raw).all():
            return fallback()
        final_loss = float(loss.detach().item())
    with torch.no_grad():
        corrected_depth, coarse, delta = _bounds.apply_control_depth_correction(native, raw, bounded=True)
        after = _sem.reprojection_error_pixels(corrected_depth, pose, intrinsics, fixed)
        final_match = _sem.correspondence_objective(corrected_depth, pose, intrinsics, fixed,
                                                     median_depth=median, objective_kind="pixel")[0]
        geometry = replace(stage1.geometry, depth_z=corrected_depth.to(depth.device, dtype=depth.dtype),
            steps_completed=stage1.geometry.steps_completed+completed, reprojection_after=after,
            final_loss=final_loss, elapsed_seconds=stage1.geometry.elapsed_seconds+time.perf_counter()-started)
        state = replace(stage1.state, arm=arm, depth_raw=raw.detach().cpu().float().clone(), steps_completed=geometry.steps_completed)
        diagnostics = dict(stage1.diagnostics)
        final_depth_diagnostics = _bounds._diagnostics("bounded", raw, state.pose_raw.to(device), delta, median)
        diagnostics.update({key: value for key, value in final_depth_diagnostics.items() if key.startswith("depth_")})
        diagnostics.update({"arm": arm, "refit_steps_requested": REFIT_STEPS, "refit_steps_completed": completed,
            "transfer_pose_exact": torch.equal(geometry.c2w, stage1.geometry.c2w),
            "emitted_reprojection_after_pixels": after, "final_emitted_reprojection_after_pixels": after,
            "final_emitted_match_loss": float(final_match.item()),
            "persistent_depth_prior_contribution": float(_depth_prior(coarse).item()),
            "pose_prior_contribution": 0., "nuisance_prior_contribution": 0.,
            "prior_contributions_at": "final_fixed_pose_refit", "final_nuisance_state": "retained_stage1_not_used_in_refit"})
        assignment = nuisance_component_index(fixed, diagnostics["components"])
        ell = decode_nuisance(state.nuisance_raw.to(device), assignment, centered=arm.startswith("centered"))
        keys = _unique_sources(fixed)
        sampled_delta = delta[0,keys[:,0],keys[:,2],keys[:,1]]
        diagnostics["per_component_nuisance"] = [dict(record, combined_delta_ell_mean_final=
            float((sampled_delta[assignment==i]+ell[assignment==i]).mean().item()) if record["unique_source_count"] else None)
            for i, record in enumerate(diagnostics["per_component_nuisance"])]
        return MechanismResult(geometry, state, diagnostics)


def refine_mechanism(depth, c2w, K, rgb, matches, arm, device, steps=320):
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if arm.startswith("soft"):
        result = _prior.refine_mechanism(depth,c2w,K,rgb,matches,"ray_center_soft_structure",device,steps)
    else:
        result = _centered_stage1(depth,c2w,K,rgb,matches,device,steps)
    stage1 = _annotate_stage1(result,depth,K,matches,arm,device,steps)
    if arm.endswith("transfer") and stage1.geometry.status == "complete":
        return refit_depth(depth,c2w,K,rgb,matches,stage1=stage1,arm=arm,device=device)
    return stage1


__all__ = ["ARMS", "MechanismResult", "MechanismState", "refine_mechanism", "replay"]
