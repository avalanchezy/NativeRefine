"""Thin native-model adapters with explicit precision and checkpoint identity."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import sys
import torch
from round2.data.contracts import Prediction,RelativeDepthPrediction
from round2.profile.cost import CostLedger


@contextmanager
def precision_scope(tf32):
    before=torch.backends.cuda.matmul.allow_tf32
    before_cudnn=torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32=tf32
    torch.backends.cudnn.allow_tf32=tf32
    try:yield
    finally:
        torch.backends.cuda.matmul.allow_tf32=before
        torch.backends.cudnn.allow_tf32=before_cudnn


class NativeAdapter:
    def __init__(self,kind,owner,device='cuda',ledger=None):
        self.kind,self.owner,self.device=kind,Path(owner),device
        self.ledger=ledger or CostLedger()
        asset_path=self.owner/'assets.json'
        assets=json.loads(asset_path.read_text()) if asset_path.exists() else {}
        old=Path(assets.get('native_owner',str(self.owner)))
        source=Path(assets.get('native_source',str(old/'external'/'native_backend')))
        self.tf32=kind=='map'
        if kind=='omega':
            checkpoint=Path(assets.get('omega416',str(self.owner/'weights/vggt_omega_1b_416_reproduce.pt')))
            if not checkpoint.is_file():raise FileNotFoundError(f'official Omega416 required: {checkpoint}')
            reference=Path(assets.get('omega_source',str(old/'reference/vggt-omega')))
            sys.path.insert(0,str(reference))
            with precision_scope(self.tf32):
                from vggt_omega.models.vggt_omega import VGGTOmega
                self.model=VGGTOmega()
                state=torch.load(checkpoint,map_location='cpu',weights_only=True)
                self.model.load_state_dict(state.get('model',state),strict=True)
                self.model.to(device).eval().requires_grad_(False)
            self.checkpoint=str(checkpoint)
        elif kind in {'map','da2','pi3x'}:
            spec=importlib.util.spec_from_file_location('correspondence_refinement_native_backend',source/'backends.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            with precision_scope(self.tf32):self.backend=module.ModelBackend(kind,old,device)
            self.model=self.backend.model
            self.checkpoint=(str(module.MAP_REFERENCE/'model') if kind=='map' else
                             str(old/'weights'/('depth_anything_v2_vits.pth' if kind=='da2' else 'pi3X.safetensors')))
        else:raise ValueError(f'unsupported native backend {kind}')

    def __call__(self,observation):
        images=observation.images
        b,v,_,h,w=images.shape
        self.ledger.record('expert' if self.kind=='da2' else 'encoder',views=b*v,pixels=b*v*h*w)
        if observation.provided_depth is not None:self.ledger.record('conditional_forward')
        with precision_scope(self.tf32):
            if self.kind=='omega':
                from vggt_omega.utils.pose_enc import encoding_to_camera
                raw=self.model(images)
                w2c,_=encoding_to_camera(raw['pose_enc'].float(),(h,w))
                bottom=w2c.new_tensor([0,0,0,1]).expand(*w2c.shape[:-2],1,4)
                pose=torch.linalg.inv(torch.cat([w2c,bottom],-2))
                return Prediction(raw['depth'][...,0].float(),pose,raw['depth_conf'].float())
            raw=self.backend(images,observation.intrinsics if self.kind=='map' else None,
                             observation.provided_depth if self.kind=='map' else None)
            if self.kind=='da2':return RelativeDepthPrediction(raw['depth'],raw['depth'].clamp_min(1e-8).reciprocal())
            return Prediction(raw['depth'],raw['c2w'],raw.get('confidence'))
