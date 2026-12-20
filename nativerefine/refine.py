"""Fit with temporary freedom; emit constrained geometry.

Stage 1 jointly updates the cameras, a compact depth field, and one temporary
log-depth variable per matched source ray. Stage 2 discards the ray variables,
fixes the cameras, and refits the compact depth field on its own. The returned
depth is ``native_depth * exp(delta)`` with a smooth, zero-mean ``delta``, so it
keeps native detail and the geometric mean of the native depth.
"""
from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch
from torch.nn import functional as F

from .matches import Matches


@dataclass(frozen=True)
class RefineConfig:
    """The single configuration used for every result in the paper."""

    joint_steps: int = 320           # Stage 1: cameras + compact depth + ray nuisance
    refit_steps: int = 80            # Stage 2: compact depth only, cameras fixed
    lr: float = 0.03                 # Adam, both stages
    cell: int = 14                   # one depth coefficient per cell x cell pixels
    depth_bound: float = 0.175       # amplitude of the centered coarse log-depth field
    rotation_bound: float = 0.05     # radians per axis
    translation_bound: float = 0.02  # per axis, times the native median depth
    ray_bound: float = 0.7           # log-depth bound of the temporary ray variables
    depth_weight: float = 0.01       # magnitude prior on the coarse depth field
    smooth_weight: float = 0.01      # gradient prior on the coarse depth field
    ray_weight: float = 1e-6         # magnitude prior on the ray variables
    center_sigma: float = 0.02       # camera-center prior, times the native median depth
    huber_delta: float = 0.005       # in units of the longer image side
    min_matches: int = 16            # below this, the native prediction is returned


@dataclass(frozen=True)
class RefineResult:
    depth: torch.Tensor                # [V, H, W] refined z-depth
    c2w: torch.Tensor                  # [V, 4, 4] refined camera-to-world poses
    status: str                        # "complete", or "fallback" with the native geometry
    reason: str | None                 # why a fallback happened
    coarse_log_depth: torch.Tensor     # [V, H // cell, W // cell], the whole depth correction
    ray_log_depth: torch.Tensor        # the discarded Stage 1 variables, for inspection only
    reprojection_before: float | None  # overlap-weighted mean match error, pixels
    reprojection_after: float | None
    seconds: float


def decode_depth(native: torch.Tensor, raw: torch.Tensor, config: RefineConfig):
    """Return the corrected depth and the bounded, zero-mean coarse log-depth field."""
    squashed = torch.tanh(raw)
    coarse = config.depth_bound * (squashed - squashed.mean())
    delta = F.interpolate(coarse[:, None], size=native.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return native * torch.exp(delta - delta.mean()), coarse


def decode_cameras(native_c2w: torch.Tensor, raw: torch.Tensor, median_depth: torch.Tensor, config: RefineConfig):
    """Right-compose a bounded SE(3) update with every camera except the first."""
    bounded = torch.tanh(raw)
    wx, wy, wz = (config.rotation_bound * bounded[:, :3]).unbind(-1)
    generator = raw.new_zeros(len(raw), 4, 4)
    generator[:, 0, 1], generator[:, 0, 2] = -wz, wy
    generator[:, 1, 0], generator[:, 1, 2] = wz, -wx
    generator[:, 2, 0], generator[:, 2, 1] = -wy, wx
    generator[:, :3, 3] = config.translation_bound * median_depth * bounded[:, 3:]
    corrected = native_c2w.clone()
    corrected[1:] = native_c2w[1:] @ torch.matrix_exp(generator)
    return corrected


def decode_rays(raw: torch.Tensor, groups, config: RefineConfig) -> torch.Tensor:
    """Bounded ray log-depths whose mean is zero within every match component."""
    q = torch.tanh(raw)
    ell = q * 0.0
    for members in groups:
        values = q[members]
        mean = values.mean()
        ell[members] = config.ray_bound * (values - mean) / (1 + mean.abs())
    return ell


def _components(matches: Matches, views: int) -> list[list[int]]:
    """Connected components of the undirected match graph, isolated views included."""
    neighbors = [set() for _ in range(views)]
    for a, b in zip(matches.source_index.tolist(), matches.target_index.tolist()):
        neighbors[a].add(b)
        neighbors[b].add(a)
    components, seen = [], set()
    for view in range(views):
        if view in seen:
            continue
        pending, members = [view], {view}
        while pending:
            for other in neighbors[pending.pop()] - members:
                members.add(other)
                pending.append(other)
        seen |= members
        components.append(sorted(members))
    return components


class _Problem:
    """One window: fixed native geometry, calibration, and matches."""

    def __init__(self, depth, c2w, K, matches, config, device):
        self.config = config
        self.depth = depth.to(device, dtype=torch.float32)
        self.c2w = c2w.to(device, dtype=torch.float32)
        self.K = K.to(device, dtype=torch.float32)
        self.matches = m = matches.to(device)
        self.views, self.height, self.width = self.depth.shape
        self.longer_side = max(self.height, self.width)
        self.median_depth = self.depth.median()
        self.sigma = config.center_sigma * float(np.median(depth.detach().cpu().double().numpy()))
        self.x, self.y = m.source_uv.long().unbind(1)
        homogeneous = torch.cat((m.source_uv, torch.ones_like(m.source_uv[:, :1])), dim=1)
        self.rays = torch.linalg.solve(self.K[m.source_index], homogeneous[..., None])[..., 0]

        # One temporary variable per unique source pixel, shared by all of its targets.
        keys = torch.cat((m.source_index[:, None], m.source_uv.long()), dim=1)
        unique, self.ray_index = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
        self.ray_count = len(unique)
        components = _components(m, self.views)
        component_of_view = torch.empty(self.views, dtype=torch.long, device=device)
        for index, members in enumerate(components):
            component_of_view[members] = index
        component_of_ray = component_of_view[unique[:, 0]]
        self.ray_groups = [component_of_ray == i for i in torch.unique(component_of_ray).tolist()]

        # The first camera of every component defines its gauge and stays fixed.
        self.camera_mask = torch.ones(self.views - 1, 1, device=device)
        for members in components:
            if members[0] > 0:
                self.camera_mask[members[0] - 1] = 0.0

    def project(self, depth, c2w, ell=None):
        """Project every matched source point into its target view."""
        m = self.matches
        z = depth[m.source_index, self.y, self.x]
        if ell is not None:
            z = z * torch.exp(ell[self.ray_index])
        relative = torch.linalg.inv(c2w[m.target_index]) @ c2w[m.source_index]
        points = (relative[:, :3, :3] @ (self.rays * z[:, None])[..., None])[..., 0] + relative[:, :3, 3]
        pixels = (self.K[m.target_index] @ points[..., None])[..., 0]
        z = points[:, 2]
        safe = torch.where(z >= 0, z.clamp_min(1e-6), z.clamp_max(-1e-6))
        return pixels[:, :2] / safe[:, None], z

    def match_loss(self, depth, c2w, ell=None):
        projected, z = self.project(depth, c2w, ell)
        weight = self.matches.overlap
        error = F.huber_loss(projected / self.longer_side, self.matches.target_uv / self.longer_side,
                             delta=self.config.huber_delta, reduction="none").sum(dim=1)
        in_front = torch.relu(1e-4 - z / self.median_depth).square().mean()
        return (error * weight).sum() / weight.sum().clamp_min(1e-8) + in_front

    def depth_prior(self, coarse):
        magnitude = coarse.square().mean()
        smooth = []
        if coarse.shape[-1] > 1:
            smooth.append((coarse[..., 1:] - coarse[..., :-1]).square().mean())
        if coarse.shape[-2] > 1:
            smooth.append((coarse[..., 1:, :] - coarse[..., :-1, :]).square().mean())
        smooth = torch.stack(smooth).mean() if smooth else coarse.new_zeros(())
        return self.config.depth_weight * magnitude + self.config.smooth_weight * smooth

    def camera_prior(self, c2w):
        movement = (c2w[1:, :3, 3] - self.c2w[1:, :3, 3]) / self.sigma
        return 0.5 / (len(self.matches) * self.longer_side**2) * movement.square().sum()

    @torch.no_grad()
    def reprojection_error(self, depth, c2w):
        if not len(self.matches):
            return None
        projected, _ = self.project(depth, c2w)
        error = torch.linalg.norm(projected - self.matches.target_uv, dim=1)
        weight = self.matches.overlap
        return float((error * weight).sum() / weight.sum())


def _minimize(loss_fn, parameters, steps, lr) -> bool:
    """Plain Adam. Returns False as soon as anything is non-finite."""
    optimizer = torch.optim.Adam(parameters, lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn()
        if not torch.isfinite(loss):
            return False
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters):
            return False
        optimizer.step()
        if not all(torch.isfinite(p).all() for p in parameters):
            return False
    return True


def refine(
    depth: torch.Tensor,
    c2w: torch.Tensor,
    K: torch.Tensor,
    matches: Matches,
    *,
    config: RefineConfig = RefineConfig(),
    device: str | torch.device | None = None,
) -> RefineResult:
    """Refine one window of feed-forward geometry.

    Args:
        depth: [V, H, W] positive z-depth predicted by any backbone.
        c2w: [V, 4, 4] camera-to-world poses (OpenCV axes), in the same unit as ``depth``.
        K: [V, 3, 3] intrinsics on the depth grid, calibrated or predicted. They stay fixed.
        matches: RGB correspondences on the same pixel grid.
        device: defaults to the device of ``depth``.
    """
    started = time.perf_counter()
    if depth.ndim != 3 or c2w.shape != (len(depth), 4, 4) or K.shape != (len(depth), 3, 3):
        raise ValueError("expected depth [V, H, W], c2w [V, 4, 4], and K [V, 3, 3]")
    if not torch.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError("depth must be finite and positive")
    if len(depth) < 2 or min(depth.shape[-2:]) < config.cell:
        raise ValueError(f"need at least two views of at least {config.cell} x {config.cell} pixels")
    device = torch.device(device) if device is not None else depth.device
    problem = _Problem(depth, c2w, K, matches, config, device)
    before = problem.reprojection_error(problem.depth, problem.c2w)

    raw_depth = torch.zeros(problem.views, problem.height // config.cell, problem.width // config.cell,
                            device=device, requires_grad=True)
    raw_camera = torch.zeros(problem.views - 1, 6, device=device, requires_grad=True)
    raw_rays = torch.zeros(problem.ray_count, device=device, requires_grad=True)

    def fallback(reason):
        return RefineResult(depth.clone(), c2w.clone(), "fallback", reason, torch.zeros_like(raw_depth).cpu(),
                            torch.zeros_like(raw_rays).cpu(), before, before, time.perf_counter() - started)

    if len(matches) < config.min_matches:
        return fallback("too_few_matches")

    def cameras():
        return decode_cameras(problem.c2w, raw_camera * problem.camera_mask, problem.median_depth, config)

    def joint_loss():
        current_depth, coarse = decode_depth(problem.depth, raw_depth, config)
        current_c2w = cameras()
        ell = decode_rays(raw_rays, problem.ray_groups, config)
        match = problem.match_loss(current_depth, current_c2w, ell)
        priors = problem.depth_prior(coarse) + problem.camera_prior(current_c2w) + config.ray_weight * ell.square().mean()
        return match + priors

    if not _minimize(joint_loss, [raw_depth, raw_camera, raw_rays], config.joint_steps, config.lr):
        return fallback("non_finite_joint_fit")
    with torch.no_grad():
        refined_c2w = cameras()
        ray_log_depth = decode_rays(raw_rays, problem.ray_groups, config)

    # Discard the ray variables: the refit must explain the matches with the compact field alone.
    def refit_loss():
        current_depth, coarse = decode_depth(problem.depth, raw_depth, config)
        return problem.match_loss(current_depth, refined_c2w) + problem.depth_prior(coarse)

    if not _minimize(refit_loss, [raw_depth], config.refit_steps, config.lr):
        return fallback("non_finite_depth_refit")
    with torch.no_grad():
        refined_depth, coarse = decode_depth(problem.depth, raw_depth, config)
        after = problem.reprojection_error(refined_depth, refined_c2w)
    return RefineResult(refined_depth.to(depth), refined_c2w.to(c2w), "complete", None, coarse.cpu(),
                        ray_log_depth.cpu(), before, after, time.perf_counter() - started)
