"""RGB-only predictions from VGGT and Depth Anything 3, on the input pixel grid.

Any other backbone works too: ``nativerefine.refine`` only needs z-depth,
camera-to-world poses, and intrinsics for the views of one window.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

VGGT_ID, VGGT_REVISION = "facebook/VGGT-1B", "860abec7937da0a4c03c41d3c269c366e82abdf9"
DA3_ID, DA3_REVISION = "depth-anything/DA3-GIANT-1.1", "72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19"


@dataclass(frozen=True)
class Prediction:
    depth: torch.Tensor  # [V, H, W]
    c2w: torch.Tensor    # [V, 4, 4]
    K: torch.Tensor      # [V, 3, 3]


def predict(name: str, images: torch.Tensor, device: str | torch.device = "cuda", checkpoint: str | None = None) -> Prediction:
    """images: [V, 3, H, W] in [0, 1]. ``checkpoint`` may be a local folder."""
    return {"vggt": _vggt, "da3": _da3}[name](images, torch.device(device), checkpoint)


def _uint8(images: torch.Tensor) -> list[np.ndarray]:
    return list((images.cpu().clamp(0, 1).permute(0, 2, 3, 1) * 255).round().to(torch.uint8).numpy())


def _finish(depth, w2c, K, size) -> Prediction:
    """Invert the extrinsics, then move depth and K to the input grid."""
    depth, w2c, K = (torch.as_tensor(v).float().cpu() for v in (depth, w2c, K))
    bottom = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(len(w2c), 1, 4)
    c2w = torch.linalg.inv(torch.cat((w2c[:, :3], bottom), dim=1))
    sy, sx = size[0] / depth.shape[-2], size[1] / depth.shape[-1]
    resize = torch.tensor([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]], dtype=torch.float64)
    depth = F.interpolate(depth[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]
    return Prediction(depth, c2w, (resize @ K.double()).float())


@torch.inference_mode()
def _vggt(images, device, checkpoint) -> Prediction:
    from PIL import Image
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    height, width = images.shape[-2:]
    if height > width:
        raise ValueError("VGGT crops portrait images; use landscape images or the da3 backbone")
    # The official "crop" preprocessing: 518 pixels wide, height rounded to a multiple of 14.
    size = (518, max(14, round(height * 518 / width / 14) * 14))
    resized = [np.asarray(Image.fromarray(a).resize(size, Image.Resampling.BICUBIC)).copy() for a in _uint8(images)]
    batch = torch.from_numpy(np.stack(resized)).permute(0, 3, 1, 2).float().to(device)[None] / 255

    if checkpoint:
        model = VGGT.from_pretrained(checkpoint)
    else:
        model = VGGT.from_pretrained(VGGT_ID, revision=VGGT_REVISION)
    model = model.to(device).eval()
    dtype = torch.bfloat16 if device.type != "cuda" or torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast(device.type, dtype=dtype):
        tokens, patch_start = model.aggregator(batch)
    w2c, K = pose_encoding_to_extri_intri(model.camera_head(tokens)[-1], batch.shape[-2:])
    depth, _ = model.depth_head(tokens, batch, patch_start)
    return _finish(depth[0, ..., 0], w2c[0], K[0], (height, width))


def _da3(images, device, checkpoint) -> Prediction:
    from depth_anything_3.api import DepthAnything3

    if checkpoint:
        model = DepthAnything3.from_pretrained(checkpoint)
    else:
        model = DepthAnything3.from_pretrained(DA3_ID, revision=DA3_REVISION)
    out = model.to(device).eval().inference(
        image=_uint8(images), process_res=504, process_res_method="upper_bound_resize",
        use_ray_pose=True, ref_view_strategy="saddle_balanced", infer_gs=False, export_dir=None)
    return _finish(out.depth, out.extrinsics, out.intrinsics, tuple(images.shape[-2:]))
