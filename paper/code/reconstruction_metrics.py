"""Evaluate saved camera/depth geometry under one common spatial scale.

The scalar is the median GT/predicted camera-Z ratio on the complete valid
window. It scales both camera centers and backprojected points. No optimization
or sample selection is performed here. Geometry uses each reconstruction's
first-camera frame, removing an arbitrary world rigid transform only.
"""
from __future__ import annotations

import numpy as np


def _window(value, ndim):
    array = np.asarray(value)
    if array.ndim == ndim + 1 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != ndim:
        raise ValueError(f'expected {ndim} dimensions, with optional singleton batch')
    return array


def coherent_metrics(depth, c2w, K, gt_depth, gt_c2w, valid):
    """Return one-scale geometry errors from a single saved multi-view window.

    Point relative error divides each first-frame 3D Euclidean residual by that
    sample's GT camera-Z depth. It is not a separately aligned point-cloud score.
    Unobserved pixels are excluded by GT validity alone. A bad prediction on
    valid support fails the case instead of improving it by dropping pixels.
    """
    predicted_depth = _window(depth, 3).astype(np.float64)
    target_depth = _window(gt_depth, 3).astype(np.float64)
    predicted_pose = _window(c2w, 3).astype(np.float64)
    target_pose = _window(gt_c2w, 3).astype(np.float64)
    calibration = _window(K, 3).astype(np.float64)
    mask = _window(valid, 3).astype(bool) & np.isfinite(target_depth) & (target_depth > 0)
    if predicted_depth.shape != target_depth.shape or mask.shape != target_depth.shape:
        raise ValueError('prediction, GT and mask shapes must agree')
    views, height, width = target_depth.shape
    if predicted_pose.shape != (views, 4, 4) or target_pose.shape != (views, 4, 4):
        raise ValueError('camera poses must be [V,4,4]')
    if calibration.shape != (views, 3, 3):
        raise ValueError('intrinsics must be [V,3,3]')
    if not mask.any():
        raise ValueError('no valid GT samples')
    if (not np.isfinite(predicted_depth[mask]).all()
            or np.any(predicted_depth[mask] <= 0)
            or not np.isfinite(predicted_pose).all()):
        raise ValueError('prediction must be finite with positive depth on full valid support')

    common_scale = float(np.median(target_depth[mask] / predicted_depth[mask]))
    pred_relative = np.linalg.inv(predicted_pose[0]) @ predicted_pose
    gt_relative = np.linalg.inv(target_pose[0]) @ target_pose
    pred_centers = pred_relative[1:, :3, 3]
    gt_centers = gt_relative[1:, :3, 3]
    translation = float(np.linalg.norm(common_scale * pred_centers - gt_centers, axis=1).mean()) if views > 1 else 0.0
    denominator = float(np.square(pred_centers).sum())
    motion_scale = max(0., float(np.sum(pred_centers * gt_centers)) / denominator) if denominator > 0 else None
    scale_gap = float(abs(np.log(common_scale / motion_scale))) if motion_scale is not None and motion_scale > 0 else None

    distance_sum = 0.0
    relative_sum = 0.0
    count = int(mask.sum())
    for view in range(views):
        ys, xs = np.nonzero(mask[view])
        pixels = np.stack((xs, ys, np.ones_like(xs)), axis=1).astype(np.float64)
        rays = pixels @ np.linalg.inv(calibration[view]).T
        pred_camera_points = rays * predicted_depth[view, ys, xs, None]
        gt_camera_points = rays * target_depth[view, ys, xs, None]
        pred_points = pred_camera_points @ pred_relative[view, :3, :3].T + pred_relative[view, :3, 3]
        gt_points = gt_camera_points @ gt_relative[view, :3, :3].T + gt_relative[view, :3, 3]
        residual = np.linalg.norm(common_scale * pred_points - gt_points, axis=1)
        distance_sum += float(residual.sum())
        relative_sum += float((residual / target_depth[view, ys, xs]).sum())

    return {
        'shared_scale': common_scale,
        'motion_scale': motion_scale,
        'shared_scale_translation_m': translation,
        'shared_scale_point_mae_m': distance_sum / count,
        'shared_scale_point_relative_error': relative_sum / count,
        'depth_motion_scale_log_gap': scale_gap,
        'valid_points': count,
        'views': views,
    }
