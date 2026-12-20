"""Small, CPU-only float64 geometry primitives.

Poses are camera-to-world transforms with column-vector semantics.  Camera axes
are OpenCV axes (x right, y down, z forward) and metric values are metres unless
the caller explicitly converts units.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np


def _float64(value) -> np.ndarray:
    return np.asarray(value, dtype=np.float64)


def relative_transform(c2w_i: np.ndarray, c2w_j: np.ndarray) -> np.ndarray:
    """Return ``inv(c2w_i) @ c2w_j`` without subtractive cancellation.

    Translation is computed as ``R_i.T @ (t_j - t_i)``.  In particular, the
    world-space translations are subtracted *before* rotation.
    """

    first, second = _float64(c2w_i), _float64(c2w_j)
    if first.shape[-2:] != (4, 4) or second.shape[-2:] != (4, 4):
        raise ValueError("camera-to-world poses must end in shape (4, 4)")
    first, second = np.broadcast_arrays(first, second)
    rotation_i = first[..., :3, :3]
    rotation_j = second[..., :3, :3]
    rotation = np.swapaxes(rotation_i, -1, -2) @ rotation_j
    delta = second[..., :3, 3] - first[..., :3, 3]
    translation = np.einsum("...ij,...j->...i", np.swapaxes(rotation_i, -1, -2), delta)
    result = np.zeros_like(first, dtype=np.float64)
    result[..., :3, :3] = rotation
    result[..., :3, 3] = translation
    result[..., 3, 3] = 1.0
    return result


def relative_cam2world(c2w: np.ndarray, reference_index: int = 0) -> np.ndarray:
    """Express every camera pose in the coordinate frame of one camera."""

    poses = _float64(c2w)
    if poses.ndim < 3 or poses.shape[-2:] != (4, 4):
        raise ValueError("c2w must have shape (..., views, 4, 4)")
    reference = np.take(poses, reference_index, axis=-3)
    return relative_transform(np.expand_dims(reference, axis=-3), poses)


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a rigid transform to column-vector 3-D points."""

    matrix, xyz = _float64(transform), _float64(points)
    if matrix.shape[-2:] != (4, 4) or xyz.shape[-1:] != (3,):
        raise ValueError("expected transform (...,4,4) and points (...,N,3)")
    return np.einsum("...ij,...nj->...ni", matrix[..., :3, :3], xyz) + matrix[..., None, :3, 3]


def pixel_rays(
    K: np.ndarray,
    image_shape: Sequence[int],
    *,
    pixels: Optional[np.ndarray] = None,
    normalize: bool = False,
    axes: str,
) -> np.ndarray:
    """Build OpenCV camera rays from calibration and integer pixel locations."""

    if axes != "opencv":
        raise ValueError("only explicitly declared OpenCV axes are supported")
    intrinsics = _float64(K)
    if intrinsics.shape != (3, 3):
        raise ValueError("K must have shape (3, 3)")
    height, width = int(image_shape[-2]), int(image_shape[-1])
    if pixels is None:
        yy, xx = np.meshgrid(np.arange(height, dtype=np.float64),
                             np.arange(width, dtype=np.float64), indexing="ij")
        homogeneous = np.stack((xx, yy, np.ones_like(xx)), axis=-1)
    else:
        coordinates = _float64(pixels)
        if coordinates.shape[-1:] != (2,):
            raise ValueError("pixels must end in (x, y) coordinates")
        homogeneous = np.concatenate((coordinates, np.ones(coordinates.shape[:-1] + (1,))), axis=-1)
    rays = np.einsum("ij,...j->...i", np.linalg.inv(intrinsics), homogeneous)
    if normalize:
        rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays


def _resolve_rays(depth: np.ndarray, K: Optional[np.ndarray], rays: Optional[np.ndarray], axes: str) -> np.ndarray:
    if (K is None) == (rays is None):
        raise ValueError("provide exactly one of K or rays")
    if axes != "opencv":
        raise ValueError("only explicitly declared OpenCV axes are supported")
    if rays is None:
        if depth.ndim < 2:
            raise ValueError("K conversion requires image-shaped depth")
        result = pixel_rays(K, depth.shape[-2:], axes=axes)
    else:
        result = _float64(rays)
    if result.shape[:-1] != depth.shape or result.shape[-1:] != (3,):
        raise ValueError("rays must have shape depth.shape + (3,)")
    if np.any(result[..., 2] <= 0):
        raise ValueError("OpenCV rays must point forward with positive z")
    return result


def z_depth_to_ray_distance(
    depth_z: np.ndarray,
    *,
    K: Optional[np.ndarray] = None,
    rays: Optional[np.ndarray] = None,
    axes: str,
) -> np.ndarray:
    """Convert camera z-depth to Euclidean distance along supplied pixel rays."""

    depth = _float64(depth_z)
    directions = _resolve_rays(depth, K, rays, axes)
    return depth * np.linalg.norm(directions, axis=-1) / directions[..., 2]


def ray_distance_to_z_depth(
    distance: np.ndarray,
    *,
    K: Optional[np.ndarray] = None,
    rays: Optional[np.ndarray] = None,
    axes: str,
) -> np.ndarray:
    """Convert Euclidean ray distance (including Hypersim) to camera z-depth.

    Hypersim callers must pass the per-pixel rays used by their declared camera
    convention; no process-global calibration is consulted.
    """

    values = _float64(distance)
    directions = _resolve_rays(values, K, rays, axes)
    return values * directions[..., 2] / np.linalg.norm(directions, axis=-1)
