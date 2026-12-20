"""Separate inference observations from supervisory geometry."""
from dataclasses import dataclass
import numpy as np
import torch

ROLES = {'FIT', 'DEV', 'CAL', 'TEST_NEW', 'REGRESSION'}


@dataclass(frozen=True, slots=True)
class ObservationBatch:
    images: torch.Tensor
    intrinsics: torch.Tensor | None = None
    provided_depth: torch.Tensor | None = None
    originals: list | None = None
    case_id: str = ''
    scene_id: str = ''
    domain: str = ''
    role: str = 'FIT'
    timestamps: tuple = ()

    def __post_init__(self):
        if self.images.ndim != 5 or self.images.shape[2] != 3:
            raise ValueError('images must be [B,V,3,H,W]')
        if self.role not in ROLES: raise ValueError('unknown data role')
        if self.timestamps and len(self.timestamps) != self.images.shape[1]:
            raise ValueError('one timestamp per view is required')
        if any(a > b for a,b in zip(self.timestamps,self.timestamps[1:])):
            raise ValueError('views must be chronological (equal-time cameras allowed)')

    def to(self, device, originals=False):
        from dataclasses import replace
        return replace(self, images=self.images.to(device),
                       intrinsics=None if self.intrinsics is None else self.intrinsics.to(device),
                       provided_depth=None if self.provided_depth is None else self.provided_depth.to(device),
                       originals=([x.to(device) for x in self.originals] if originals and self.originals else self.originals))


@dataclass(frozen=True, slots=True)
class SupervisionBatch:
    depth_z: np.ndarray
    valid: np.ndarray
    c2w: np.ndarray
    depth_type: str = 'z'
    alignment_scope: str = 'window'

    def __post_init__(self):
        if self.depth_type != 'z': raise ValueError('convert supervision to z-depth first')
        if self.depth_z.shape != self.valid.shape: raise ValueError('depth and valid mask shapes differ')
        if np.asarray(self.c2w).dtype != np.float64:
            raise ValueError('GT c2w must be float64 from original annotations')


@dataclass(frozen=True, slots=True)
class Prediction:
    depth_z: torch.Tensor
    c2w: torch.Tensor
    confidence: torch.Tensor | None = None
    pointmap: torch.Tensor | None = None
    depth_type: str = 'z'

    def __post_init__(self):
        if self.depth_type != 'z': raise ValueError('Prediction contract requires z-depth')

    def numpy(self):
        return {k:v.detach().cpu().numpy() for k,v in
                [('depth_z',self.depth_z),('c2w',self.c2w),('confidence',self.confidence),('pointmap',self.pointmap)]
                if v is not None}


@dataclass(frozen=True, slots=True)
class RelativeDepthPrediction:
    relative_depth: torch.Tensor
    relative_inverse_depth: torch.Tensor
    semantics: str = 'DA2_relative_inverse_depth_not_metric'
