"""RGB correspondences from RoMa v2, filtered as in the paper."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .matches import Matches


class RoMaMatcher:
    """Dense RoMa v2 matching between consecutive views.

    Each direction keeps source pixels on an 8-pixel grid with overlap >= 0.5 and
    forward-backward error <= 1.5 px, thinned evenly to at most 1024 matches.
    RoMa v2 chooses its own device: CUDA if available.
    """

    def __init__(self, *, stride: int = 8, min_overlap: float = 0.5, max_cycle_error: float = 1.5, max_matches: int = 1024):
        from romav2 import RoMaV2
        from romav2.device import device

        self.device = device
        self.model = RoMaV2(RoMaV2.Cfg(compile=False)).eval()
        self.model.apply_setting("base")
        self.model.bidirectional = True
        self.stride, self.min_overlap = stride, min_overlap
        self.max_cycle_error, self.max_matches = max_cycle_error, max_matches

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> Matches:
        """images: [V, 3, H, W] in [0, 1]. Returns matches on the same pixel grid."""
        images = images.to(self.device)
        parts = []
        for a in range(len(images) - 1):
            parts += self._match_pair(images, a, a + 1)
        return Matches.concatenate(parts)

    def _match_pair(self, images, a, b):
        height, width = images.shape[-2:]
        out = self.model.match(images[a:a + 1], images[b:b + 1])
        ab, ba = (_to_pixels(_resize(out[k], height, width)) for k in ("warp_AB", "warp_BA"))
        overlap_ab, overlap_ba = (_resize(out[k], height, width)[..., 0] for k in ("overlap_AB", "overlap_BA"))
        return [self._select(ab, ba, overlap_ab, a, b), self._select(ba, ab, overlap_ba, b, a)]

    def _select(self, forward, backward, overlap, source, target) -> Matches:
        height, width = forward.shape[:2]
        size = forward.new_tensor([width, height])
        x, y = torch.meshgrid(torch.arange(width, device=forward.device),
                              torch.arange(height, device=forward.device), indexing="xy")
        pixels = torch.stack((x, y), dim=-1).float()
        sampled = F.grid_sample(backward.permute(2, 0, 1)[None], (2 * forward / size - 1 + 1 / size)[None],
                                mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        cycle = torch.linalg.norm(sampled - pixels, dim=-1)

        grid = (slice(self.stride // 2, None, self.stride),) * 2
        source_uv, target_uv = pixels[grid].reshape(-1, 2), forward[grid].reshape(-1, 2)
        overlap, cycle = overlap[grid].reshape(-1), cycle[grid].reshape(-1)
        keep = (torch.isfinite(target_uv).all(dim=1) & (target_uv >= 0).all(dim=1) & (target_uv <= size - 1).all(dim=1)
                & (overlap >= self.min_overlap) & (cycle <= self.max_cycle_error))
        chosen = keep.nonzero().flatten()
        if len(chosen) > self.max_matches:
            positions = np.rint(np.linspace(0, len(chosen) - 1, self.max_matches)).astype(np.int64)
            chosen = chosen[torch.from_numpy(positions).to(chosen.device)]
        index = torch.full((len(chosen),), source, dtype=torch.long)
        return Matches(index, torch.full_like(index, target), source_uv[chosen].cpu(), target_uv[chosen].cpu(),
                       overlap[chosen].cpu(), cycle[chosen].cpu())


def _resize(value: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """[1, h, w, C] -> [height, width, C]."""
    return F.interpolate(value.permute(0, 3, 1, 2), size=(height, width), mode="bilinear",
                         align_corners=False)[0].permute(1, 2, 0)


def _to_pixels(warp: torch.Tensor) -> torch.Tensor:
    """RoMa warps use [-1, 1] over the image area; ours are pixel centers at integers."""
    height, width = warp.shape[:2]
    return (warp + 1) / 2 * warp.new_tensor([width, height]) - 0.5
