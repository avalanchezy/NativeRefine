"""Directed pixel correspondences between the views of one window."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


@dataclass(frozen=True)
class Matches:
    """N directed matches. Pixel coordinates are (x, y), with integer pixel centers.

    ``source_uv`` must lie on the pixel grid, because it indexes the source depth map.
    ``target_uv`` is sub-pixel and must lie inside the target image.
    """

    source_index: torch.Tensor  # [N] source view
    target_index: torch.Tensor  # [N] target view
    source_uv: torch.Tensor     # [N, 2]
    target_uv: torch.Tensor     # [N, 2]
    overlap: torch.Tensor       # [N] matcher confidence, used as the match weight
    cycle_error: torch.Tensor   # [N] forward-backward error in pixels (bookkeeping only)

    def __post_init__(self) -> None:
        count = len(self.source_index)
        if any(len(getattr(self, f.name)) != count for f in fields(self)):
            raise ValueError("all match fields must have the same length")
        if self.source_uv.shape != (count, 2) or self.target_uv.shape != (count, 2):
            raise ValueError("source_uv and target_uv must be [N, 2]")

    def __len__(self) -> int:
        return len(self.source_index)

    def to(self, device: str | torch.device) -> "Matches":
        return Matches(*(getattr(self, f.name).to(device) for f in fields(self)))

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, **{f.name: getattr(self, f.name).cpu().numpy() for f in fields(self)})

    @classmethod
    def load(cls, path: str | Path) -> "Matches":
        with np.load(path, allow_pickle=False) as saved:
            return cls(*(torch.from_numpy(saved[f.name].copy()) for f in fields(cls)))

    @classmethod
    def concatenate(cls, parts: Sequence["Matches"]) -> "Matches":
        return cls(*(torch.cat([getattr(p, f.name) for p in parts]) for f in fields(cls)))
