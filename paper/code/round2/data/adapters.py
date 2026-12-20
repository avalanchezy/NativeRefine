"""Load prepared observation/supervision pairs without exposing GT to models."""
from pathlib import Path
import numpy as np
import torch
from .contracts import ObservationBatch,SupervisionBatch


def load_case(row,root=None):
    root=Path(root or '.')
    with np.load(root/row['npz'],allow_pickle=False) as saved:
        source=saved['images']
        images=torch.from_numpy(source.copy()).float()
        if source.dtype==np.uint8:images=images/255.
        if images.ndim==4:images=images[None]
        intrinsic=torch.from_numpy(saved['intrinsics'].copy()).float() if 'intrinsics' in saved else None
        # Conditional depth is a declared observation, never the GT depth field.
        provided=torch.from_numpy(saved['provided_depth'].copy()).float() if 'provided_depth' in saved else None
        obs=ObservationBatch(images,intrinsic,provided,case_id=row['id'],scene_id=row.get('scene',row.get('group','')),
                             domain=row.get('domain',row.get('dataset','')),role=row['role'],
                             timestamps=tuple(row.get('timestamps',())))
        sup=SupervisionBatch(saved['depth_z'].copy(),saved['valid'].astype(bool),saved['c2w'].copy())
    return obs,sup
