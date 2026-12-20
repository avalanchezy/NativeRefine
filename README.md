# NativeRefine

**English** | [简体中文](README_zh.md)

Official code for **NativeRefine: Nuisance-Aware Refinement of Feed-Forward 3D Geometry** (ICLR 2027).
[Yi Zhu](https://github.com/avalanchezy), Zheyu Wang, Wanzi Xiao

![Returning the temporary depth crumples the surface; discarding it keeps the surface clean](assets/teaser.png)

NativeRefine adapts a frozen 3D prediction to its scene using RGB matches, with no training. It takes the
depth, cameras, and intrinsics of any feed-forward model and works in two stages:

1. **Joint fit, 320 steps.** Update the cameras, a compact depth field (one value per 14 × 14 pixels), and one
   temporary depth variable per matched ray.
2. **Depth refit, 80 steps.** Discard the temporary variables, fix the cameras, and refit the compact field.

The output is the native depth times a smooth correction, so it keeps the detail of the prediction and the
geometric mean of its depth.

## Results

- **The discard matters.** Over 652 model-window pairs, returning the temporary depth raises point error by more
  than 5% in 472 pairs. NativeRefine does so in 38.
- **Known intrinsics (MapAnything, Pi3X).** Point and translation errors improve together in 10 of 12 settings,
  against the native prediction and also against bundle adjustment with the same refit. On two held-out recordings,
  translation error falls by 27.6% for MapAnything and 26.9% for Pi3X.
- **Predicted intrinsics (VGGT, Depth Anything 3).** Point error improves in 9 of 12 settings.

One configuration, the default in this code, gives all of these results on 600 windows from nuScenes, TartanAir,
and TUM RGB-D.

## Install

You need Python 3.10+ and a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) (tested with 2.8).

```bash
git clone https://github.com/avalanchezy/NativeRefine
cd NativeRefine
pip install -e ".[demo]"
pip install --no-deps "romav2 @ git+https://github.com/Parskatt/RoMaV2@v2.0.0"
pip install "vggt @ git+https://github.com/facebookresearch/vggt@a288dd0f14786c93483e45524328726ab7b1b4ce"
```

The paper uses RoMa v2.0.0. Pip cannot install one of the requirements that version lists, so `--no-deps` skips the
list; the `demo` extra already covers what it needs. To use Depth Anything 3 as the backbone, also run:

```bash
pip install "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

## Demo: images in, geometry out

```bash
python demo.py --images examples/teddy --output outputs/teddy
```

This runs VGGT, RoMa v2, and NativeRefine, and saves `native.ply`, `refined.ply`, and `geometry.npz`. On the example,
the mean match error drops from 1.12 to 0.47 px. Use
`--backbone da3` for Depth Anything 3, and point `--images` at your own folder of overlapping images in capture
order. The first run downloads the model weights, and PyTorch asks once whether to trust the DINOv3 code that
RoMa v2 loads.

One RTX 5070 Ti with 16 GB of VRAM is enough for the whole pipeline, because the models run one after the other.
Refinement takes about 7 s per window on it.

## Use it with your own model

`refine` needs only tensors, so any backbone works:

```python
from nativerefine import refine
from nativerefine.matching import RoMaMatcher

matches = RoMaMatcher()(images)  # images: [V, 3, H, W] in [0, 1]
result = refine(
    depth,    # [V, H, W] z-depth
    c2w,      # [V, 4, 4] camera-to-world, OpenCV axes, same unit as depth
    K,        # [V, 3, 3] intrinsics on the depth grid
    matches,
    device="cuda",
)
result.depth, result.c2w  # refined geometry
```

- If you have calibrated intrinsics, pass them as `K`. The camera gains are larger and more consistent.
- The matcher pairs consecutive views, so keep the images in capture order. For other view graphs, build a
  `nativerefine.Matches` yourself.
- With fewer than 16 matches, `refine` returns the native geometry and sets `result.status` to `"fallback"`.
- `nativerefine.metrics.evaluate` computes the paper's metrics: P, ST, R, and SA-T.

## Reproduce the paper's tables

[`paper/`](paper/) holds the original experiment code, the saved scores, and the scripts that build the result tables.
No GPU or model weights are needed. The tests check that the package returns exactly the same geometry as the
experiment code:

```bash
pip install -e ".[test]"
pytest
```

## Citation

```bibtex
@inproceedings{zhu2027nativerefine,
  title     = {NativeRefine: Nuisance-Aware Refinement of Feed-Forward 3D Geometry},
  author    = {Zhu, Yi and Wang, Zheyu and Xiao, Wanzi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License and credits

Our code is released under the [MIT License](LICENSE). The models are separate downloads with their own licenses;
the default VGGT-1B and DA3-GIANT-1.1 weights are for non-commercial use (CC BY-NC 4.0).

This project builds on [RoMa v2](https://github.com/Parskatt/RoMaV2), [VGGT](https://github.com/facebookresearch/vggt),
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3),
[MapAnything](https://github.com/facebookresearch/map-anything), and [Pi3](https://github.com/yyfz/Pi3). The images in
`examples/teddy` and in the teaser come from the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)
(CC BY 4.0).
