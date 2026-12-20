"""Images in, refined geometry out: python demo.py --images examples/teddy --output outputs/teddy"""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from nativerefine import Matches, refine
from nativerefine.io import load_images, save_ply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="folder of 2 or more overlapping images, in capture order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backbone", choices=("vggt", "da3"), default="vggt")
    parser.add_argument("--checkpoint", help="local backbone checkpoint folder (default: download from Hugging Face)")
    parser.add_argument("--long-side", type=int, default=448, help="working resolution")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    images = load_images(args.images, args.long_side)
    print(f"{len(images)} views at {images.shape[-1]} x {images.shape[-2]}")

    # The backbone and the matcher run one after the other, so 16 GB of VRAM is enough.
    from nativerefine.backbones import predict
    started = time.perf_counter()
    native = predict(args.backbone, images, args.device, args.checkpoint)
    torch.cuda.empty_cache()
    print(f"native prediction: {time.perf_counter() - started:.1f} s, including model loading")

    from nativerefine.matching import RoMaMatcher
    started = time.perf_counter()
    matches: Matches = RoMaMatcher()(images)
    torch.cuda.empty_cache()
    print(f"matching: {len(matches)} matches, {time.perf_counter() - started:.1f} s, including model loading")

    result = refine(native.depth, native.c2w, native.K, matches, device=args.device)
    print(f"refinement: {result.status}, {result.seconds:.1f} s")
    if result.status == "complete":
        print(f"mean match error: {result.reprojection_before:.2f} -> {result.reprojection_after:.2f} px")
    else:
        print(f"returned the native prediction ({result.reason})")

    matches.save(args.output / "matches.npz")
    np.savez_compressed(args.output / "geometry.npz", K=native.K, native_depth=native.depth, native_c2w=native.c2w,
                        refined_depth=result.depth, refined_c2w=result.c2w)
    save_ply(args.output / "native.ply", native.depth, native.c2w, native.K, images)
    save_ply(args.output / "refined.ply", result.depth, result.c2w, native.K, images)
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
