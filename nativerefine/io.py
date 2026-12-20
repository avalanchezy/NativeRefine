"""Image loading and point-cloud export."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_images(folder: str | Path, long_side: int = 448) -> torch.Tensor:
    """Load a folder in name order, resized to [V, 3, H, W] with sides divisible by 14."""
    from PIL import Image

    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if len(paths) < 2:
        raise ValueError(f"{folder} needs at least two images")
    images, size = [], None
    for path in paths:
        image = Image.open(path).convert("RGB")
        if size is None:
            scale = long_side / max(image.size)
            size = tuple(max(14, round(side * scale / 14) * 14) for side in image.size)
        images.append(np.asarray(image.resize(size, Image.Resampling.BILINEAR) if image.size != size else image))
    return torch.from_numpy(np.stack(images).copy()).permute(0, 3, 1, 2).float() / 255


def save_ply(path: str | Path, depth: torch.Tensor, c2w: torch.Tensor, K: torch.Tensor, images: torch.Tensor) -> None:
    """Fuse all views into one colored point cloud in the world frame."""
    views, height, width = depth.shape
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1).double().reshape(-1, 3)
    rays = pixels @ torch.linalg.inv(K.double().cpu()).transpose(1, 2)
    points = rays * depth.double().cpu().reshape(views, -1, 1)
    pose = c2w.double().cpu()
    points = points @ pose[:, :3, :3].transpose(1, 2) + pose[:, None, :3, 3]
    vertex = np.empty(views * height * width, dtype=[(n, "<f4") for n in "xyz"] + [(n, "u1") for n in ("red", "green", "blue")])
    for i, name in enumerate("xyz"):
        vertex[name] = points[..., i].reshape(-1).numpy()
    colors = (images.cpu().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).reshape(-1, 3).numpy()
    for i, name in enumerate(("red", "green", "blue")):
        vertex[name] = colors[:, i]
    properties = "".join(f"property {'float' if n in 'xyz' else 'uchar'} {n}\n" for n in vertex.dtype.names)
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(vertex)}\n{properties}end_header\n"
    with open(path, "wb") as file:
        file.write(header.encode("ascii"))
        vertex.tofile(file)
