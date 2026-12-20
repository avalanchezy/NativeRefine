# NativeRefine

[English](README.md) | **简体中文**

ICLR 2027 论文 **NativeRefine: Nuisance-Aware Refinement of Feed-Forward 3D Geometry** 的官方代码。
[Yi Zhu](https://github.com/avalanchezy)、Zheyu Wang、Wanzi Xiao

![返回临时深度，表面会变得皱巴巴；丢弃它，表面依然干净](assets/teaser.png)

NativeRefine 利用图像匹配，把冻结模型的三维预测调整到当前场景，不需要训练。输入是任意前馈模型给出的深度、相机和内参，
分两步完成：

1. **联合拟合，320 步。** 同时优化相机、一个紧凑的深度场（每 14 × 14 像素一个值），以及每条匹配射线上的一个临时深度变量。
2. **深度重拟合，80 步。** 丢弃临时变量，固定相机，只重新拟合紧凑深度场。

输出是原始深度乘以一个平滑的修正，因此保留了原预测的细节，深度的几何平均值也不变。

## 结果

- **丢弃这一步很关键。** 在 652 个"模型–窗口"组合中，如果返回临时深度，有 472 个的点误差会恶化 5% 以上；NativeRefine 只有 38 个。
- **已知内参（MapAnything、Pi3X）。** 12 种设置中有 10 种，点误差和平移误差同时下降；无论是和原始预测比，还是和"光束法平差 + 相同的重拟合"比，
  都是 10 种。在两段预留的测试序列上，MapAnything 的平移误差下降 27.6%，Pi3X 下降 26.9%。
- **预测内参（VGGT、Depth Anything 3）。** 12 种设置中有 9 种点误差下降。

以上结果来自 nuScenes、TartanAir 和 TUM RGB-D 的 600 个窗口，全部使用同一套参数，也就是代码里的默认值。

## 安装

需要 Python 3.10 以上，以及 CUDA 版的 [PyTorch](https://pytorch.org/get-started/locally/)（在 2.8 上测试过）。

```bash
git clone https://github.com/avalanchezy/NativeRefine
cd NativeRefine
pip install -e ".[demo]"
pip install --no-deps "romav2 @ git+https://github.com/Parskatt/RoMaV2@v2.0.0"
pip install "vggt @ git+https://github.com/facebookresearch/vggt@a288dd0f14786c93483e45524328726ab7b1b4ce"
```

论文使用的是 RoMa v2.0.0。它声明的依赖里有一项 pip 装不上，所以要加 `--no-deps`，其余依赖已包含在 `demo` 选项里。
如果想用 Depth Anything 3 作为基础模型，再运行：

```bash
pip install "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

## Demo：输入图片，输出三维几何

```bash
python demo.py --images examples/teddy --output outputs/teddy
```

这条命令依次运行 VGGT、RoMa v2 和 NativeRefine，并保存 `native.ply`（原始点云）、`refined.ply`（精化后的点云）和 `geometry.npz`。
在这个示例上，平均匹配误差从 1.12 像素降到 0.47 像素。
加上 `--backbone da3` 可以换成 Depth Anything 3。想用自己的图片，就把 `--images` 指向一个文件夹，里面的图片要相互重叠，并按拍摄顺序命名。
首次运行会下载模型权重，PyTorch 还会问一次是否信任 RoMa v2 用到的 DINOv3 代码。

各个模型依次运行，所以一张 16 GB 显存的 RTX 5070 Ti 就能跑完整个流程，每个窗口的精化大约需要 7 秒。

## 接入你自己的模型

`refine` 只需要张量输入，所以任何基础模型都能用：

```python
from nativerefine import refine
from nativerefine.matching import RoMaMatcher

matches = RoMaMatcher()(images)  # images：[V, 3, H, W]，取值 [0, 1]
result = refine(
    depth,    # [V, H, W]，z 深度
    c2w,      # [V, 4, 4]，相机到世界的位姿，OpenCV 坐标轴，单位与深度一致
    K,        # [V, 3, 3]，与深度图分辨率对应的内参
    matches,
    device="cuda",
)
result.depth, result.c2w  # 精化后的几何
```

- 如果有标定好的内参，请直接作为 `K` 传入，相机的提升会更大、更稳定。
- 匹配只在相邻视图之间进行，所以图片要按拍摄顺序排列。如果需要其他配对方式，可以自己构造 `nativerefine.Matches`。
- 匹配点少于 16 个时，`refine` 会返回原始几何，并把 `result.status` 设为 `"fallback"`。
- `nativerefine.metrics.evaluate` 可以计算论文里的指标：P、ST、R 和 SA-T。

## 复现论文表格

[`paper/`](paper/) 里有原始实验代码、保存的分数和生成结果表格的脚本，不需要 GPU，也不需要模型权重。
测试会检查这个包的输出和实验代码完全一致：

```bash
pip install -e ".[test]"
pytest
```

## 引用

```bibtex
@inproceedings{zhu2027nativerefine,
  title     = {NativeRefine: Nuisance-Aware Refinement of Feed-Forward 3D Geometry},
  author    = {Zhu, Yi and Wang, Zheyu and Xiao, Wanzi},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## 许可与致谢

我们的代码采用 [MIT 许可证](LICENSE)。各个模型需要单独下载，遵循各自的许可；默认使用的 VGGT-1B 和 DA3-GIANT-1.1 权重仅限非商业用途（CC BY-NC 4.0）。

本项目使用了 [RoMa v2](https://github.com/Parskatt/RoMaV2)、[VGGT](https://github.com/facebookresearch/vggt)、
[Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)、
[MapAnything](https://github.com/facebookresearch/map-anything) 和 [Pi3](https://github.com/yyfz/Pi3)。
`examples/teddy` 中的图片和题图来自 [TUM RGB-D 数据集](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)（CC BY 4.0）。
