"""Locked seven-arm final evaluation; prediction preparation never opens GT."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import date
import json
import inspect
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

import dense_control_runner as dense
import paper_runner as paper
import scale_transfer_refinement as scale

FRESH_SEQUENCES = (
    "rgbd_dataset_freiburg3_nostructure_texture_far",
    "rgbd_dataset_freiburg3_teddy",
)
METHODS = ("native", "centered_joint", "candidate_warm_transfer", "ba_native_depth",
           "ba_native_refit", "candidate_native_depth", "candidate_native_refit")


def load_lock(path):
    lock = json.loads(Path(path).read_text(encoding="utf-8"))
    date.fromisoformat(lock["date"])
    if (lock.get("method"), lock.get("stage1_steps"), lock.get("refit_steps")) != ("centered_transfer", 320, 80):
        raise ValueError("final candidate requires locked centered_transfer 320 + 80")
    if lock.get("seed") != 42 or set(lock.get("comparators", [])) != set(METHODS):
        raise ValueError("lock requires seed42 and all seven comparators")
    if set(lock.get("sequences", [])) != set(FRESH_SEQUENCES):
        raise ValueError("lock sequences differ from FRESH_TUM_PROTOCOL")
    if lock.get("old_cohorts_previously_observed") is not True:
        raise ValueError("old CAL/TUM must be acknowledged as previously observed")
    identity = lock.get("source_identity", {})
    if not isinstance(identity, dict) or not all(identity.get(k) for k in
            ("method", "checkpoints", "matcher", "scorer", "fallback", "rotation_diagnostic")):
        raise ValueError("lock requires method/checkpoint/matcher/scorer/fallback source_identity")
    return lock


def final_rows(rows, roles, lock, *, fresh):
    if not roles or any(role not in ("CAL", "TEST_NEW") for role in roles):
        raise ValueError("final roles must be CAL or TEST_NEW")
    selected = paper._select_rows(rows, roles, None)
    if len({row["id"] for row in selected}) != len(selected):
        raise ValueError("duplicate manifest IDs")
    result = []
    for row in selected:
        if fresh and (row["role"] != "TEST_NEW" or row["group"] not in lock["sequences"]):
            raise ValueError("fresh sequence/role is not predeclared")
        result.append(dict(row, evaluation_phase="fresh_frozen" if fresh else "previously_observed"))
    return result


def _deterministic(lock, device):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(lock["seed"])
    np.random.seed(lock["seed"])
    torch.manual_seed(lock["seed"])
    torch.use_deterministic_algorithms(True)


def _save_replay(result, path, native, metadata, method):
    # A failed joint/transfer explicitly emits the native fallback, without a decoder round trip.
    mode = "bounded_refit" if result.geometry.status == "complete" else "native"
    dense.save_compact_control(path, result.state, depth_mode=mode, method=method,
                               metadata=dict(metadata, diagnostics=result.diagnostics))
    state, saved_mode, _ = dense.load_compact_control(path)
    depth, camera = dense.replay_compact_control(native.depth_z, state, saved_mode)
    if not torch.equal(depth.cpu(), result.geometry.depth_z.cpu()) or not torch.equal(camera.cpu(), result.geometry.c2w.cpu()):
        raise RuntimeError(f"compact replay mismatch: {path.name}")


def _check_live_identity(actual, lock, backbone):
    checkpoints, matcher = lock["source_identity"]["checkpoints"], lock["source_identity"]["matcher"]
    if not isinstance(checkpoints, dict) or not isinstance(matcher, dict):
        raise ValueError("live inference requires structured locked checkpoint and matcher paths")
    expected = {"checkpoint": checkpoints["mapanything_model" if backbone == "map" else "pi3x"],
                "native_adapter": checkpoints["adapter"], "native_backend": checkpoints["backend"],
                "matcher_source": matcher["reference"], "roma_checkpoint": matcher["roma"],
                "superpoint_checkpoint": matcher["superpoint"]}
    for key, value in expected.items():
        if key not in actual or Path(actual[key]).resolve() != Path(value).resolve():
            raise ValueError(f"locked source identity mismatch for {key}: {actual.get(key)} != {value}")
    if actual["matcher_variant"] != matcher["variant"] or actual["tf32"] != (backbone == "map"):
        raise ValueError("locked matcher variant or native precision mismatch")


def prepare_sources(rows, *, root, output_dir, backbone, lock, owner, device,
                    native_cache_dir=None, matches_dir=None, ba_predictions_dir=None):
    """Persist/replay native and both candidate stages, then prediction-only proper BA."""
    out, root = Path(output_dir).resolve(), Path(root).resolve()
    out.mkdir(parents=True, exist_ok=False)
    dirs = {key: out / key for key in ("native", "matches", "candidate_compact", "joint_compact", "ba_compact")}
    for directory in dirs.values():
        directory.mkdir()
    _deterministic(lock, device)
    if (native_cache_dir is None) != (matches_dir is None):
        raise ValueError("native and match replay directories must be supplied together")
    live = native_cache_dir is None
    sem = dense._controls._sem
    if live:
        if owner is None or not Path(owner).is_dir():
            raise FileNotFoundError("live native inference requires the existing owner directory")
        for path in (sem.ROMAV2_CHECKPOINT, sem.SUPERPOINT_CHECKPOINT):
            if not path.is_file():
                raise FileNotFoundError(f"required offline matcher checkpoint: {path}")
    context = sem._reference_context(sem.GGPT_REFERENCE) if live else nullcontext()
    receipts = []
    actual_identity = {"native_cache": str(native_cache_dir), "matches_cache": str(matches_dir)}
    started = time.perf_counter()
    with context:
        if live:
            from matching import init_match_models, match_images
            from round2.models.native_adapter import NativeAdapter
            adapter = NativeAdapter(backbone, owner, device)
            models = init_match_models("romav2-base", device)
            actual_identity = {"native_adapter": inspect.getfile(NativeAdapter),
                "checkpoint": adapter.checkpoint, "tf32": adapter.tf32,
                "assets_json": str(Path(owner) / "assets.json") if (Path(owner) / "assets.json").is_file() else None,
                "assets_resolution": "explicit file or frozen NativeAdapter defaults",
                "matcher_source": str(sem.GGPT_REFERENCE), "matcher_variant": "romav2-base",
                "roma_checkpoint": str(sem.ROMAV2_CHECKPOINT), "superpoint_checkpoint": str(sem.SUPERPOINT_CHECKPOINT)}
            if hasattr(adapter, "backend"):
                actual_identity["native_backend"] = inspect.getfile(type(adapter.backend).__init__)
            _check_live_identity(actual_identity, lock, backbone)
        for row in rows:
            case_started = time.perf_counter()
            case_id = str(row["id"])
            print(f"[prepare] {row['role']} {case_id}", flush=True)
            rgb, K, _ = paper._load_inference_inputs(row, root)
            rgb_device = rgb.to(device)
            paper._synchronize_if_cuda(device)
            native_started = time.perf_counter()
            if live:
                observation = paper.ObservationBatch(
                    images=rgb[None].to(device), intrinsics=K.to(device), case_id=case_id,
                    scene_id=str(row.get("scene", row["group"])),
                    domain=str(row.get("domain", row.get("dataset", ""))), role=str(row["role"]),
                    timestamps=tuple(row.get("timestamps", ())),
                )
                with torch.no_grad():
                    native = adapter(observation)
            else:
                native = paper._load_native(Path(native_cache_dir) / f"{case_id}.npz")
            paper._synchronize_if_cuda(device)
            native_seconds = time.perf_counter() - native_started
            matching_started = time.perf_counter()
            if live:
                matches, match_receipt = sem.match_window(models, rgb_device, match_images,
                                                          capture_directions=not receipts)
            else:
                matches = sem.load_matches(Path(matches_dir) / f"{case_id}.npz")
                match_receipt = {"pair_model_calls": 0, "source": str(Path(matches_dir) / f"{case_id}.npz")}
            paper._synchronize_if_cuda(device)
            matching_seconds = time.perf_counter() - matching_started
            paper._validate_native(native, rgb)
            native_path = dirs["native"] / f"{case_id}.npz"
            paper._save_native(native_path, native)
            saved_native = paper._load_native(native_path)
            if not torch.equal(native.depth_z.cpu(), saved_native.depth_z) or not torch.equal(native.c2w.cpu(), saved_native.c2w):
                raise RuntimeError(f"native persistence mismatch: {case_id}")
            np.savez_compressed(dirs["matches"] / f"{case_id}.npz", **matches.numpy_dict())
            # Prestage before optimize: the frozen decoder returns to input device.
            native = paper.Prediction(native.depth_z.to(device), native.c2w.to(device), None, None)
            joint = scale.refine_mechanism(native.depth_z, native.c2w, K, rgb_device, matches,
                                           "centered_joint", device, lock["stage1_steps"])
            if joint.geometry.status == "complete":
                warm = scale.refit_depth(native.depth_z, native.c2w, K, rgb_device, matches,
                                         stage1=joint, arm=lock["method"], device=device)
            else:
                warm = replace(joint, state=replace(joint.state, arm=lock["method"]),
                               diagnostics=dict(joint.diagnostics, arm=lock["method"]))
            metadata = {"case_id": case_id, "role": row["role"], "evaluation_phase": row["evaluation_phase"],
                        "backbone": backbone, "source_identity": lock["source_identity"],
                        "stage1_steps": lock["stage1_steps"], "refit_steps": lock["refit_steps"]}
            _save_replay(joint, dirs["joint_compact"] / f"{case_id}__centered_joint.npz", native, metadata, "centered_joint")
            _save_replay(warm, dirs["candidate_compact"] / f"{case_id}__centered_transfer.npz", native, metadata, "centered_transfer")
            if warm.geometry.status == "complete" and not torch.equal(joint.geometry.c2w, warm.geometry.c2w):
                raise RuntimeError("joint and warm successful cameras differ")
            receipts.append({"case_id": case_id, "role": row["role"], "evaluation_phase": row["evaluation_phase"],
                             "native_replay_exact": True, "compact_replay_exact": True,
                             "matching": match_receipt, "joint_status": joint.geometry.status,
                             "warm_status": warm.geometry.status, "seconds": time.perf_counter() - case_started,
                             "timing_seconds": {"native_inference_or_cache": native_seconds, "matching_or_cache": matching_seconds,
                                 "candidate_joint": joint.geometry.elapsed_seconds,
                                 "candidate_refit": warm.geometry.elapsed_seconds - joint.geometry.elapsed_seconds,
                                 "candidate_total": warm.geometry.elapsed_seconds}})
    ba_receipts = []
    if ba_predictions_dir is None:
        import ba_identifiable as ba
        ba_receipts = ba.predict_rows(rows, out / "ba_solver", matches_dir=dirs["matches"], root=root,
                                    native_cache_dir=dirs["native"], backbone=backbone, pycolmap_module=ba._load_pycolmap())
    elif (Path(ba_predictions_dir).parent / "prediction_manifest.json").is_file():
        saved_receipts = json.loads((Path(ba_predictions_dir).parent / "prediction_manifest.json").read_text(encoding="utf-8"))
        selected_ids = {row["id"] for row in rows}
        ba_receipts = [receipt for receipt in saved_receipts["rows"] if receipt["id"] in selected_ids]
    by_id = {record["id"]: record for record in ba_receipts}
    for row in rows:
        case_id = str(row["id"])
        receipt = by_id.get(case_id)
        if receipt is not None and receipt.get("role") != row["role"]:
            raise ValueError(f"BA receipt role mismatch: {case_id}")
        if receipt is not None and receipt["status"] != "complete":
            c2w = paper._load_native(dirs["native"] / f"{case_id}.npz").c2w
            status, reason = receipt["status"], receipt["reason"]
        elif ba_predictions_dir is not None:
            c2w, status, reason, source = dense._load_ba_source(Path(ba_predictions_dir) / f"{case_id}.npz",
                                                             case_id=case_id, role=row["role"])
            if receipt is None:
                receipt = {"id": case_id, "status": status, "reason": reason, "source": source,
                           "prediction": str(Path(ba_predictions_dir) / f"{case_id}.npz")}
                ba_receipts.append(receipt)
        elif receipt["status"] == "complete":
            c2w, status, reason, _ = dense._load_ba_source(Path(receipt["prediction"]), case_id=case_id, role=row["role"])
        else:
            c2w = paper._load_native(dirs["native"] / f"{case_id}.npz").c2w
            status, reason = receipt["status"], receipt["reason"]
        np.savez_compressed(dirs["ba_compact"] / f"{case_id}.npz", c2w=c2w.cpu().numpy(),
                            metadata_json=np.asarray(json.dumps({"case_id": case_id, "role": row["role"],
                            "source_status": status, "source_reason": reason, "solver_receipt": receipt,
                            "native_fallback_not_ba_solution": status != "complete"})))
    report = {"selected_ids": [row["id"] for row in rows], "gt_in_prediction": False,
              "compact_replay_exact_before_gt": True, "native_model_calls": len(rows) if live else 0,
              "source_identity": lock["source_identity"], "case_receipts": receipts,
              "actual_source_identity": actual_identity,
              "ba_receipts": ba_receipts, "seconds": time.perf_counter() - started,
              "module_sources": {"final_runner": __file__, "paper_runner": paper.__file__, "scale": scale.__file__}}
    paper._write_json(out / "preparation.json", dense._json_numbers(report))
    return report


def rotation_diagnostic(predicted_c2w, gt_c2w):
    """Uniform first-reference relative SO(3) projection; never changes original scores."""
    pred = np.asarray(predicted_c2w, dtype=np.float64).reshape(-1, 4, 4)[:, :3, :3]
    truth = np.asarray(gt_c2w, dtype=np.float64).reshape(-1, 4, 4)[:, :3, :3]
    pred_relative, gt_relative = pred[0].T @ pred[1:], truth[0].T @ truth[1:]
    def project(value):
        u, _, vt = np.linalg.svd(value)
        correction = np.broadcast_to(np.eye(3), value.shape).copy()
        correction[:, 2, 2] = np.linalg.det(u @ vt)
        return u @ correction @ vt
    error = np.swapaxes(project(pred_relative), -1, -2) @ project(gt_relative)
    skew = np.stack((error[:, 2, 1] - error[:, 1, 2], error[:, 0, 2] - error[:, 2, 0],
                     error[:, 1, 0] - error[:, 0, 1]), axis=1)
    sine = np.linalg.norm(skew, axis=1) / 2
    cosine = (np.trace(error, axis1=-2, axis2=-1) - 1) / 2
    angles = np.degrees(np.arctan2(sine, cosine))
    return {"mean_deg": float(angles.mean()), "pair_degrees": angles.tolist(), "pair_count": len(angles),
            "pred_relative_orthogonality_max": float(np.linalg.norm(np.swapaxes(pred_relative, -1, -2) @ pred_relative - np.eye(3), axis=(1, 2)).max()),
            "gt_relative_orthogonality_max": float(np.linalg.norm(np.swapaxes(gt_relative, -1, -2) @ gt_relative - np.eye(3), axis=(1, 2)).max()),
            "convention": "float64 first-reference relative R; project pred and GT by SVD det correction; atan2"}


def score_joint(rows, *, root, output_dir, device):
    """Add the saved joint ablation to the unchanged reviewed six-output scorer."""
    out = Path(output_dir)
    document = json.loads((out / "dense/per_case_scores.json").read_text(encoding="utf-8"))
    cases = document["cases"]
    by_id = {row["id"]: row for row in rows}
    if [case["case_id"] for case in cases] != [row["id"] for row in rows]:
        raise RuntimeError("full cohort accounting mismatch")
    for case in cases:
        case_id = case["case_id"]
        row = by_id[case_id]
        native = paper._load_native(out / "sources/native" / f"{case_id}.npz")
        state, mode, metadata = dense.load_compact_control(out / "sources/joint_compact" / f"{case_id}__centered_joint.npz")
        depth, c2w = dense.replay_compact_control(native.depth_z.to(device), state, mode)
        prediction = paper.Prediction(depth, c2w, None, None)
        _, K, _ = paper._load_inference_inputs(row, Path(root))
        supervision = paper._load_supervision(row, Path(root))
        score = dense.score_prediction(prediction, supervision)
        gradient = dense._controls._sem.gradient_diagnostic(depth, supervision)
        score["valid_neighbor_log_gradient_mae"] = gradient["valid_neighbor_log_gradient_mae"]
        if score["raw"]["coverage"] != case["scores"]["native"]["raw"]["coverage"]:
            raise RuntimeError("joint is not on common seven-arm depth support")
        if gradient["valid_neighbor_count"] != case["gradient_diagnostic"]["valid_neighbor_count"]:
            raise RuntimeError("joint has inconsistent gradient support")
        case["scores"]["centered_joint"] = score
        case["coherent_metrics"]["centered_joint"] = dense.coherent_metrics(
            depth.cpu().numpy(), c2w.cpu().numpy(), K.numpy(), supervision.depth_z, supervision.c2w, supervision.valid)
        case["arms"]["centered_joint"] = {"status": state.status, "fallback": state.status != "complete",
                                              "reason": state.reason, "steps_completed": state.steps_completed,
                                              "diagnostics": metadata["diagnostics"]}
        cameras = {"native": native.c2w.numpy(), "centered_joint": c2w.cpu().numpy()}
        for method in dense.METHODS:
            control, _, _ = dense.load_compact_control(out / "dense/compact" / f"{case_id}__{method}.npz")
            cameras[method] = control.c2w.numpy()
        case["rotation_precision_diagnostic"] = {method: rotation_diagnostic(camera, supervision.c2w)
                                                 for method, camera in cameras.items()}
    document["schema"] = "geometryten.final.cases.v1"
    paper._write_json(out / "per_case_scores.json", dense._json_numbers(document))
    return cases


def run_final(rows, *, root, output_dir, backbone, roles, lock_path, owner=None,
              fresh=False, device="cuda", native_cache_dir=None, matches_dir=None, ba_predictions_dir=None):
    lock = load_lock(lock_path)  # Must precede directory creation, downloads, callbacks or native forward.
    selected = final_rows(rows, roles, lock, fresh=fresh)
    if fresh and native_cache_dir is not None:
        raise ValueError("fresh evaluation must use live native/matcher inference")
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    paper._write_json(out / "FINAL_METHOD_LOCK.json", lock)
    paper._write_json(out / "manifest.json", {"rows": selected})
    started = time.perf_counter()
    try:
        preparation = prepare_sources(selected, root=root, output_dir=out / "sources", backbone=backbone,
            lock=lock, owner=owner, device=device, native_cache_dir=native_cache_dir,
            matches_dir=matches_dir, ba_predictions_dir=ba_predictions_dir)
        report = dense.run_dense_controls(selected, root=root, output_dir=out / "dense", backbone=backbone,
            roles=roles, native_cache_dir=out / "sources/native", matches_dir=out / "sources/matches",
            ba_predictions_dir=out / "sources/ba_compact", candidate_compact_dir=out / "sources/candidate_compact", device=device)
        cases = score_joint(selected, root=root, output_dir=out, device=device)
        by_role = {}
        for role in roles:
            subset = [case for case in cases if case["role"] == role]
            if not subset:
                continue
            groups, equal = paper._summarize_cases(subset, METHODS)
            by_role[role] = {"row_count": len(subset), "input_ids": [case["case_id"] for case in subset],
                             "per_group_means": groups, "equal_group_means": equal,
                             "paired_equal_group_deltas_vs_native": paper._paired_deltas(subset, METHODS),
                             "coherent_equal_group_means": dense._coherent_equal_group(subset, METHODS)}
            group_ids = sorted({case["group_id"] for case in subset})
            by_role[role]["so3_projected_rotation_deg_equal_group"] = {
                method: float(np.mean([np.mean([c["rotation_precision_diagnostic"][method]["mean_deg"]
                    for c in subset if c["group_id"] == group]) for group in group_ids])) for method in METHODS}
        report.update(schema="geometryten.final.summary.v1", methods=list(METHODS), by_role=by_role,
                      method_lock=lock, preparation=preparation, fresh_real_tum_validation=fresh,
                      scratch_cache_survives=False, wall_seconds=time.perf_counter() - started)
        report["cost"].update(native_model_calls=preparation["native_model_calls"],
            pair_model_calls=sum(receipt["matching"].get("pair_model_calls", 0) for receipt in preparation["case_receipts"]),
            preparation_seconds=preparation["seconds"], full_pipeline_wall_seconds=report["wall_seconds"])
        report["counts"]["fallback_by_method"]["centered_joint"] = sum(c["arms"]["centered_joint"]["fallback"] for c in cases)
        paper._write_json(out / "summary.json", dense._json_numbers(report))
        return report
    except Exception as error:
        paper._write_json(out / "failure.json", {"status": "failed", "selected_ids": [r["id"] for r in selected],
                           "reason": f"{type(error).__name__}: {error}", "partial_cohort_reportable": False})
        raise


def export_durable(source, destination):
    """Allowlist small evidence only; native/matches/source PNGs never leave scratch."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not (source / "summary.json").is_file():
        raise ValueError("durable export requires full successful evaluation")
    destination.mkdir(parents=True, exist_ok=False)
    scratch_root = Path(os.environ["TMPDIR"]).resolve() if os.environ.get("TMPDIR") else source
    def portable(value):
        if isinstance(value, dict):
            return {key: portable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [portable(item) for item in value]
        if isinstance(value, str):
            return value.replace(str(scratch_root), "scratch-relative:")
        return value
    json_files = ["summary.json", "per_case_scores.json", "manifest.json", "FINAL_METHOD_LOCK.json",
                  "sources/preparation.json", "dense/summary.json", "dense/per_case_scores.json"]
    json_files += [name for name in ("source_manifest.json", "staging_receipt.json") if (source / name).is_file()]
    for relative in json_files:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        paper._write_json(target, portable(json.loads((source / relative).read_text(encoding="utf-8"))))
    for relative in ("sources/joint_compact", "sources/candidate_compact", "sources/ba_compact", "dense/compact"):
        (destination / relative).mkdir(parents=True, exist_ok=True)
        for path in (source / relative).glob("*.npz"):
            with np.load(path, allow_pickle=False) as saved:
                values = {key: saved[key] for key in saved.files}
            values["metadata_json"] = np.asarray(json.dumps(portable(json.loads(str(values["metadata_json"].item())))))
            np.savez_compressed(destination / relative / path.name, **values)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--backbone", choices=("map", "pi3x"), required=True)
    parser.add_argument("--roles", nargs="+", choices=("CAL", "TEST_NEW"), required=True)
    parser.add_argument("--method-lock", required=True)
    parser.add_argument("--owner")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--native-cache-dir")
    parser.add_argument("--matches-dir")
    parser.add_argument("--ba-predictions-dir")
    parser.add_argument("--durable-dir")
    parser.add_argument("--source-index")
    parser.add_argument("--staging-receipt")
    parser.add_argument("--device", default="cuda")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    report = run_final(paper._read_manifest(Path(args.manifest)), root=args.root, output_dir=args.output_dir,
                       backbone=args.backbone, roles=args.roles, lock_path=args.method_lock, owner=args.owner,
                       fresh=args.fresh, device=args.device, native_cache_dir=args.native_cache_dir,
                       matches_dir=args.matches_dir, ba_predictions_dir=args.ba_predictions_dir)
    for origin, filename in ((args.source_index, "source_manifest.json"), (args.staging_receipt, "staging_receipt.json")):
        if origin:
            paper._write_json(Path(args.output_dir) / filename, json.loads(Path(origin).read_text(encoding="utf-8")))
    if args.durable_dir:
        export_durable(args.output_dir, args.durable_dir)
    print(json.dumps({"status": report["status"], "selected_rows": report["selected_rows"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
