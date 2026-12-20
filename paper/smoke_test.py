"""Real synthetic three-view cached 320+80 run; no external assets or downloads."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def run(output_dir):
    import final_evaluation_runner as runner
    torch.set_num_threads(1)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    native, matches, ba = (root / name for name in ("native", "matches", "ba"))
    for path in (native, matches, ba):
        path.mkdir()
    depth = np.full((1, 3, 28, 28), 2., dtype=np.float32)
    poses = np.tile(np.eye(4, dtype=np.float32), (1, 3, 1, 1))
    poses[0, :, 0, 3] = [0., .2, .4]
    intrinsics = np.tile(np.array([[20., 0., 13.], [0., 24., 11.], [0., 0., 1.]], np.float32), (3, 1, 1))
    uv = np.stack((np.arange(18) % 6 + 8, np.arange(18) // 6 + 9), axis=1).astype(np.float32)
    source = root / "input.npz"
    np.savez(source, images=np.zeros((3, 3, 28, 28), np.uint8), intrinsics=intrinsics,
             depth_z=depth[0], c2w=poses[0].astype(np.float64), valid=np.ones((3, 28, 28), bool))
    np.savez(native / "case.npz", depth_z=depth, c2w=poses)
    np.savez(matches / "case.npz", source_index=np.zeros(18, np.int64), target_index=np.ones(18, np.int64),
             source_uv=uv, target_uv=uv - np.array([1., 0.], np.float32), overlap=np.ones(18, np.float32),
             cycle_error=np.zeros(18, np.float32))
    ba_pose = poses.astype(np.float64)
    ba_pose[0, 1, 0, 3] = .234567890123
    np.savez(ba / "case.npz", c2w=ba_pose)
    row = {"id": "case", "role": "CAL", "group": "synthetic-scene", "dataset": "synthetic", "npz": "input.npz"}
    (root / "manifest.json").write_text(json.dumps({"rows": [row]}), encoding="utf-8")
    lock_path = Path(__file__).resolve().parent / "evidence/FINAL_METHOD_LOCK.json"
    out = root / "run"
    gt_reads = []
    original_getitem = np.lib.npyio.NpzFile.__getitem__
    def guarded_getitem(saved, key):
        if Path(saved.zip.filename).resolve() == source and key in ("depth_z", "c2w", "valid"):
            assert (out / "sources/preparation.json").is_file(), "GT loaded before preparation"
            assert (out / "sources/joint_compact/case__centered_joint.npz").is_file()
            assert (out / "sources/candidate_compact/case__centered_transfer.npz").is_file()
            assert all((out / "dense/compact" / f"case__{method}.npz").is_file() for method in runner.dense.METHODS), "GT loaded before dense predictions"
            gt_reads.append(key)
        return original_getitem(saved, key)
    np.lib.npyio.NpzFile.__getitem__ = guarded_getitem
    try:
        report = runner.run_final([row], root=root, output_dir=out, backbone="map", roles=["CAL"],
            lock_path=lock_path, device="cpu", native_cache_dir=native, matches_dir=matches,
            ba_predictions_dir=ba)
    finally:
        np.lib.npyio.NpzFile.__getitem__ = original_getitem
    joint, _, _ = runner.dense.load_compact_control(out / "sources/joint_compact/case__centered_joint.npz")
    warm, mode, _ = runner.dense.load_compact_control(out / "sources/candidate_compact/case__centered_transfer.npz")
    replay_depth, replay_camera = runner.dense.replay_compact_control(torch.from_numpy(depth), warm, mode)
    canonical = runner.scale.refine_mechanism(torch.from_numpy(depth), torch.from_numpy(poses),
        torch.from_numpy(intrinsics), torch.zeros(3, 3, 28, 28),
        runner.dense._controls._sem.load_matches(matches / "case.npz"), "centered_transfer", "cpu", 320)
    assert torch.equal(replay_depth, canonical.geometry.depth_z)
    assert torch.equal(replay_camera, canonical.geometry.c2w)
    assert torch.equal(warm.depth_raw, canonical.state.depth_raw)
    assert torch.equal(warm.nuisance_raw, canonical.state.nuisance_raw)
    assert torch.equal(joint.c2w, warm.c2w)
    assert joint.steps_completed == 320 and warm.steps_completed == 400
    case = json.loads((out / "per_case_scores.json").read_text())["cases"][0]
    assert set(case["scores"]) == set(runner.METHODS)
    assert set(case["rotation_precision_diagnostic"]) == set(runner.METHODS)
    assert all(case["arms"][method]["status"] == "complete" for method in runner.METHODS if method != "native")
    arrays = {"depth": replay_depth.numpy(), "camera": replay_camera.numpy(),
              "depth_raw": warm.depth_raw.numpy(), "nuisance_raw": warm.nuisance_raw.numpy(),
              "joint_depth_raw": joint.depth_raw.numpy()}
    for method in runner.dense.METHODS:
        state, depth_mode, _ = runner.dense.load_compact_control(out / "dense/compact" / f"case__{method}.npz")
        result_depth, result_camera = runner.dense.replay_compact_control(torch.from_numpy(depth), state, depth_mode)
        arrays[method + "_depth"], arrays[method + "_camera"] = result_depth.numpy(), result_camera.numpy()
    np.savez(root / "arithmetic.npz", **arrays)
    modules = (runner, runner.dense, runner.scale, runner.scale._prior, runner.scale._parent,
               runner.scale._split, runner.scale._bounds, runner.scale._sem, runner.paper,
               sys.modules["round2.core.geometry64"], sys.modules["round2.eval.score"])
    receipt = {"gt_reads_after_all_predictions": len(gt_reads), "joint_steps": joint.steps_completed,
               "transfer_steps": warm.steps_completed, "methods": len(case["scores"]),
               "native_model_calls": report["preparation"]["native_model_calls"],
               "module_files": [module.__file__ for module in modules], "synthetic_only": True}
    (root / "smoke_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in receipt.items() if key != "module_files"}))
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
    run(args.output_dir)


if __name__ == "__main__":
    main()
