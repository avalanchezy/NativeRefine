"""Scores reported in the paper, computed in float64 for one window."""
from __future__ import annotations

import numpy as np


def _array(value) -> np.ndarray:
    return (value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)).astype(np.float64)


def _rotation(value: np.ndarray) -> np.ndarray:
    """Closest rotation in the Frobenius norm."""
    u, _, vt = np.linalg.svd(value)
    sign = np.broadcast_to(np.eye(3), value.shape).copy()
    sign[:, 2, 2] = np.linalg.det(u @ vt)
    return u @ sign @ vt


def evaluate(depth, c2w, K, gt_depth, gt_c2w, gt_K, valid=None) -> dict[str, float]:
    """Return P (relative), ST (gt unit), R (degrees), and SA_T (gt unit); lower is better.

    P and ST share one scale, the median gt/predicted depth ratio of the window.
    R and SA_T score the cameras alone, with a separate least-squares scale for SA_T.
    """
    depth, c2w, K, gt_depth, gt_c2w, gt_K = map(_array, (depth, c2w, K, gt_depth, gt_c2w, gt_K))
    mask = np.isfinite(gt_depth) & (gt_depth > 0)
    if valid is not None:
        mask &= _array(valid) > 0
    if not mask.any() or not np.isfinite(depth[mask]).all() or (depth[mask] <= 0).any():
        raise ValueError("need valid ground truth, and finite positive predicted depth wherever it is valid")
    scale = np.median(gt_depth[mask] / depth[mask])
    relative, gt_relative = np.linalg.inv(c2w[0]) @ c2w, np.linalg.inv(gt_c2w[0]) @ gt_c2w

    total = 0.0
    for v in range(len(depth)):
        y, x = np.nonzero(mask[v])
        pixels = np.stack((x, y, np.ones_like(x)), axis=1).astype(np.float64)
        points = (pixels @ np.linalg.inv(K[v]).T) * depth[v, y, x, None]
        target = (pixels @ np.linalg.inv(gt_K[v]).T) * gt_depth[v, y, x, None]
        points = points @ relative[v, :3, :3].T + relative[v, :3, 3]
        target = target @ gt_relative[v, :3, :3].T + gt_relative[v, :3, 3]
        total += (np.linalg.norm(scale * points - target, axis=1) / gt_depth[v, y, x]).sum()

    t, gt_t = relative[1:, :3, 3], gt_relative[1:, :3, 3]
    # Camera-only scores use R_0^T (C_i - C_0) and rotations projected onto SO(3).
    tau, gt_tau = ((p[1:, :3, 3] - p[0, :3, 3]) @ p[0, :3, :3] for p in (c2w, gt_c2w))
    denominator = np.square(tau).sum()
    motion_scale = max(0.0, (tau * gt_tau).sum() / denominator) if denominator > 0 else 1.0
    a, b = (_rotation(p[0, :3, :3].T @ p[1:, :3, :3]) for p in (c2w, gt_c2w))
    e = np.swapaxes(a, 1, 2) @ b
    skew = np.stack((e[:, 2, 1] - e[:, 1, 2], e[:, 0, 2] - e[:, 2, 0], e[:, 1, 0] - e[:, 0, 1]), axis=1)
    angle = np.degrees(np.arctan2(np.linalg.norm(skew, axis=1) / 2, (np.trace(e, axis1=1, axis2=2) - 1) / 2))
    return {
        "P": float(total / mask.sum()),
        "ST": float(np.linalg.norm(scale * t - gt_t, axis=1).mean()),
        "R": float(angle.mean()),
        "SA_T": float(np.linalg.norm(motion_scale * tau - gt_tau, axis=1).mean()),
    }
