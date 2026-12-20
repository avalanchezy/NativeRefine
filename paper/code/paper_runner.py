"""Run frozen paper refinement arms with a prediction-before-supervision barrier."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

import correspondence_probe as _sem
from paper_refinement import ARMS, OptimizationResult, refine
from round2.data.adapters import load_case
from round2.data.contracts import ObservationBatch, Prediction
from scale_probe import SCORE_METRICS, score_prediction


PAPER_ROLES = ("FIT", "DEV", "CAL", "TEST_NEW")
METRIC_UNITS = {
    "depth_raw_mae_m": "metres",
    "depth_raw_rmse_m": "metres",
    "depth_raw_abs_rel": "unitless",
    "pose_rotation_deg": "degrees",
    "pose_raw_translation_m": "metres",
    "depth_scale_aligned_mae_m": "metres",
    "depth_scale_aligned_rmse_m": "metres",
    "depth_scale_aligned_abs_rel": "unitless",
    "pose_scale_aligned_translation_m": "metres",
    "valid_neighbor_log_gradient_mae": "absolute log-depth difference",
}


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = document.get("rows") if isinstance(document, Mapping) else document
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError("manifest must be a row list or an object containing rows")
    return [dict(row) for row in rows]


def _resolve(path: str | Path, root: Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def _native_source_path(
    row: Mapping[str, Any],
    root: Path,
    backbone: str,
    override_dir: Path | None,
) -> Path | None:
    """Resolve an explicit replay, or a verified MapAnything row cache."""
    if override_dir is not None:
        return (override_dir / f"{row['id']}.npz").resolve()
    if backbone != "map" or not row.get("native_cache"):
        return None
    candidate = _resolve(str(row["native_cache"]), root)
    return candidate if candidate.is_file() else None


def _load_inference_inputs(
    row: Mapping[str, Any], root: Path,
) -> tuple[torch.Tensor, torch.Tensor, Path]:
    path = _resolve(str(row["npz"]), root)
    with np.load(path, allow_pickle=False) as saved:
        source = saved["images"]
        images = torch.from_numpy(source.copy()).float()
        if source.dtype == np.uint8:
            images /= 255.0
        if "intrinsics" not in saved:
            raise ValueError(f"case {row['id']} has no calibrated intrinsics")
        intrinsics = torch.from_numpy(saved["intrinsics"].copy()).float()
    if images.ndim == 5 and images.shape[0] == 1:
        images = images[0]
    if intrinsics.ndim == 4 and intrinsics.shape[0] == 1:
        intrinsics = intrinsics[0]
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("case RGB must be [V,3,H,W]")
    if intrinsics.shape != (images.shape[0], 3, 3):
        raise ValueError("case intrinsics must be [V,3,3]")
    return images, intrinsics, path


def _load_supervision(row: Mapping[str, Any], root: Path):
    """The only runner boundary that opens supervision, after prediction save."""
    _, supervision = load_case(row, root)
    return supervision


def _load_native(path: Path) -> Prediction:
    with np.load(path, allow_pickle=False) as saved:
        depth_key = "depth_z" if "depth_z" in saved else "depth"
        if depth_key not in saved or "c2w" not in saved:
            raise ValueError(f"native cache {path} needs depth_z/depth and c2w")
        depth = torch.from_numpy(saved[depth_key].copy())
        c2w = torch.from_numpy(saved["c2w"].copy())
        confidence = torch.from_numpy(saved["confidence"].copy()) if "confidence" in saved else None
        pointmap = torch.from_numpy(saved["pointmap"].copy()) if "pointmap" in saved else None
    return Prediction(depth, c2w, confidence, pointmap)


def _save_native(path: Path, prediction: Prediction) -> None:
    values = {
        "depth_z": prediction.depth_z.detach().cpu().numpy(),
        "c2w": prediction.c2w.detach().cpu().numpy(),
    }
    if prediction.confidence is not None:
        values["confidence"] = prediction.confidence.detach().cpu().numpy()
    if prediction.pointmap is not None:
        values["pointmap"] = prediction.pointmap.detach().cpu().numpy()
    np.savez_compressed(path, **values)


def _validate_native(native: Prediction, rgb: torch.Tensor) -> None:
    depth = _sem._batched_depth(native.depth_z)
    pose = _sem._batched_poses(native.c2w)
    if depth.shape[:2] != pose.shape[:2] or pose.shape[-2:] != (4, 4):
        raise ValueError("native depth/c2w window-view shapes differ")
    if depth.shape[0] != 1 or depth.shape[1] != rgb.shape[0]:
        raise ValueError("runner accepts one native window with one prediction per RGB view")
    if depth.shape[-2:] != rgb.shape[-2:]:
        raise ValueError("native depth and RGB spatial shapes differ")


def _as_prediction(result: OptimizationResult, native: Prediction) -> Prediction:
    return Prediction(
        result.depth_z,
        result.c2w,
        native.confidence,
        native.pointmap,
    )


def _save_predictions(path: Path, predictions: Mapping[str, Prediction]) -> None:
    values: dict[str, np.ndarray] = {}
    for arm, prediction in predictions.items():
        values[f"depth_z_{arm}"] = prediction.depth_z.detach().cpu().numpy().astype(np.float32)
        values[f"c2w_{arm}"] = prediction.c2w.detach().cpu().numpy().astype(np.float32)
    np.savez_compressed(path, **values)


def _mean(records: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [
        float(record[key]) for record in records
        if record.get(key) is not None and np.isfinite(record[key])
    ]
    return float(np.mean(values)) if values else None


def _gradient_coverage(cases: Sequence[Mapping[str, Any]]) -> dict[str, int | float]:
    total_cases = len(cases)
    eligible_cases = sum(bool(case["gradient_diagnostic"]["applicable"]) for case in cases)
    groups = {str(case["group_id"]) for case in cases}
    eligible_groups = {
        str(case["group_id"])
        for case in cases if case["gradient_diagnostic"]["applicable"]
    }
    return {
        "eligible_cases": eligible_cases,
        "total_cases": total_cases,
        "eligible_case_fraction": eligible_cases / total_cases if total_cases else 0.0,
        "eligible_groups": len(eligible_groups),
        "total_groups": len(groups),
        "eligible_group_fraction": len(eligible_groups) / len(groups) if groups else 0.0,
        "valid_neighbor_count": sum(
            int(case["gradient_diagnostic"]["valid_neighbor_count"]) for case in cases
        ),
    }


def _summarize_cases(
    cases: Sequence[Mapping[str, Any]], arms: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for case in cases:
        grouped.setdefault(str(case["group_id"]), []).append(case)
    per_group: dict[str, Any] = {}
    for group, records in sorted(grouped.items()):
        per_group[group] = {}
        for arm in arms:
            arm_summary = {
                score_name: {
                    metric: _mean(
                        [record["scores"][arm][score_name] for record in records], metric,
                    )
                    for metric in SCORE_METRICS
                }
                for score_name in ("raw", "one_window_aligned")
            }
            arm_summary["valid_neighbor_log_gradient_mae"] = _mean(
                [record["scores"][arm] for record in records],
                "valid_neighbor_log_gradient_mae",
            )
            arm_summary["valid_neighbor_log_gradient_mae_coverage"] = {
                "eligible_cases": sum(
                    bool(record["gradient_diagnostic"]["applicable"])
                    for record in records
                ),
                "total_cases": len(records),
                "valid_neighbor_count": sum(
                    int(record["gradient_diagnostic"]["valid_neighbor_count"])
                    for record in records
                ),
            }
            per_group[group][arm] = arm_summary
    equal_group: dict[str, Any] = {}
    gradient_coverage = _gradient_coverage(cases)
    for arm in arms:
        equal_group[arm] = {
            score_name: {
                metric: _mean(
                    [summary[arm][score_name] for summary in per_group.values()], metric,
                )
                for metric in SCORE_METRICS
            }
            for score_name in ("raw", "one_window_aligned")
        }
        equal_group[arm]["valid_neighbor_log_gradient_mae"] = _mean(
            [summary[arm] for summary in per_group.values()],
            "valid_neighbor_log_gradient_mae",
        )
        equal_group[arm]["valid_neighbor_log_gradient_mae_coverage"] = dict(
            gradient_coverage
        )
    return per_group, equal_group


def _paired_deltas(
    cases: Sequence[Mapping[str, Any]], arms: Sequence[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for arm in arms:
        if arm == "native":
            continue
        result[arm] = {}
        for score_name in ("raw", "one_window_aligned"):
            result[arm][score_name] = {}
            for metric in SCORE_METRICS:
                per_group: dict[str, list[float]] = {}
                for case in cases:
                    value = case["scores"][arm][score_name].get(metric)
                    native = case["scores"]["native"][score_name].get(metric)
                    if value is not None and native is not None:
                        per_group.setdefault(str(case["group_id"]), []).append(
                            float(value) - float(native)
                        )
                result[arm][score_name][metric] = (
                    float(np.mean([np.mean(values) for values in per_group.values()]))
                    if per_group else None
                )
        gradient_per_group = {}
        for case in cases:
            value = case["scores"][arm].get("valid_neighbor_log_gradient_mae")
            native = case["scores"]["native"].get("valid_neighbor_log_gradient_mae")
            if value is not None and native is not None:
                gradient_per_group.setdefault(str(case["group_id"]), []).append(
                    float(value) - float(native)
                )
        result[arm]["valid_neighbor_log_gradient_mae"] = (
            float(np.mean([np.mean(values) for values in gradient_per_group.values()]))
            if gradient_per_group else None
        )
        result[arm]["valid_neighbor_log_gradient_mae_coverage"] = _gradient_coverage(cases)
    return result


def _synchronize_if_cuda(device: str | torch.device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _select_rows(
    rows: Sequence[Mapping[str, Any]], roles: Sequence[str], limit: int | None,
) -> list[dict[str, Any]]:
    if len(set(roles)) != len(roles):
        raise ValueError("duplicate role selection")
    unsupported = sorted(set(roles) - set(PAPER_ROLES))
    if unsupported:
        raise ValueError(f"unsupported role selection: {unsupported}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    selected = [dict(row) for row in rows if row.get("role") in set(roles)]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("paper runner selected no rows")
    return selected


def run_paper(
    rows: Sequence[Mapping[str, Any]],
    *,
    root: str | Path,
    output_dir: str | Path,
    backbone: str,
    roles: Sequence[str],
    arms: Sequence[str] = ARMS,
    steps: int = 80,
    limit: int | None = None,
    device: str = "cuda",
    owner: str | Path = PROJECT_ROOT,
    matches_dir: str | Path | None = None,
    native_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Predict every selected arm, persist it, then load and score supervision."""
    if backbone not in ("map", "pi3x"):
        raise ValueError("backbone must be map or pi3x")
    if len(set(arms)) != len(arms):
        raise ValueError("duplicate arm selection")
    unsupported_arms = sorted(set(arms) - set(ARMS))
    if unsupported_arms:
        raise ValueError(f"unsupported arm selection: {unsupported_arms}")
    if "native" not in arms:
        raise ValueError("native arm is required for paired paper reporting")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    selected = _select_rows(rows, roles, limit)
    root_path = Path(root).resolve()
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=False)
    native_output = output_path / "native"
    matches_output = output_path / "matches"
    prediction_output = output_path / "predictions"
    for path in (native_output, matches_output, prediction_output):
        path.mkdir()
    replay_matches = None if matches_dir is None else Path(matches_dir).resolve()
    replay_native = None if native_cache_dir is None else Path(native_cache_dir).resolve()

    started = time.perf_counter()
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    adapter = None
    native_model_calls = 0
    native_cache_replays = 0
    live_matching = replay_matches is None
    matching_context = _sem._reference_context(_sem.GGPT_REFERENCE) if live_matching else nullcontext()
    if live_matching:
        for asset in (_sem.ROMAV2_CHECKPOINT, _sem.SUPERPOINT_CHECKPOINT):
            if not asset.exists():
                raise FileNotFoundError(f"required offline matcher asset is missing: {asset}")

    cases = []
    total_pair_calls = 0
    total_native_seconds = 0.0
    total_matching_seconds = 0.0
    optimization_seconds = {arm: 0.0 for arm in arms}
    with matching_context:
        if live_matching:
            from matching import init_match_models, match_images
            match_models = init_match_models("romav2-base", device)
        for position, row in enumerate(selected, start=1):
            case_started = time.perf_counter()
            print(f"[case {position}/{len(selected)}] {row['role']} {row['id']}", flush=True)
            rgb, intrinsics, input_path = _load_inference_inputs(row, root_path)
            rgb_device = rgb.to(device)

            _synchronize_if_cuda(device)
            native_started = time.perf_counter()
            source_native_path = _native_source_path(
                row, root_path, backbone, replay_native,
            )
            if source_native_path is not None:
                native = _load_native(source_native_path)
                native_cache_replays += 1
            else:
                if adapter is None:
                    from round2.models.native_adapter import NativeAdapter
                    adapter = NativeAdapter(backbone, owner, device)
                observation = ObservationBatch(
                    images=rgb[None].to(device),
                    intrinsics=intrinsics.to(device),
                    case_id=str(row["id"]),
                    scene_id=str(row.get("scene", row.get("group", ""))),
                    domain=str(row.get("domain", row.get("dataset", ""))),
                    role=str(row["role"]),
                    timestamps=tuple(row.get("timestamps", ())),
                )
                with torch.no_grad():
                    native = adapter(observation)
                native_model_calls += 1
            _validate_native(native, rgb)
            _synchronize_if_cuda(device)
            native_seconds = time.perf_counter() - native_started
            total_native_seconds += native_seconds
            native_path = (native_output / f"{row['id']}.npz").resolve()
            _save_native(native_path, native)

            matching_started = time.perf_counter()
            source_matches_path = None
            if replay_matches is not None:
                source_matches_path = (replay_matches / f"{row['id']}.npz").resolve()
                matches = _sem.load_matches(source_matches_path)
                pair_calls = 0
            else:
                matches, match_receipt = _sem.match_window(
                    match_models,
                    rgb_device,
                    match_images,
                    capture_directions=not cases,
                )
                pair_calls = int(match_receipt["pair_model_calls"])
            matching_seconds = time.perf_counter() - matching_started
            total_matching_seconds += matching_seconds
            total_pair_calls += pair_calls
            matches_path = (matches_output / f"{row['id']}.npz").resolve()
            np.savez_compressed(matches_path, **matches.numpy_dict())

            results: dict[str, OptimizationResult] = {}
            predictions: dict[str, Prediction] = {}
            for arm in arms:
                result = refine(
                    native.depth_z,
                    native.c2w,
                    intrinsics,
                    rgb_device,
                    matches,
                    arm,
                    device,
                    steps,
                )
                results[arm] = result
                predictions[arm] = _as_prediction(result, native)
                optimization_seconds[arm] += result.elapsed_seconds
            predictions_path = (prediction_output / f"{row['id']}.npz").resolve()
            _save_predictions(predictions_path, predictions)

            # Hard evaluation barrier: this is the first supervision read.
            supervision = _load_supervision(row, root_path)
            scores = {}
            gradient_diagnostics = {}
            for arm in arms:
                score = score_prediction(predictions[arm], supervision)
                diagnostic = _sem.gradient_diagnostic(predictions[arm].depth_z, supervision)
                gradient_diagnostics[arm] = diagnostic
                score["valid_neighbor_log_gradient_mae"] = diagnostic[
                    "valid_neighbor_log_gradient_mae"
                ]
                scores[arm] = score
            raw_coverages = [scores[arm]["raw"]["coverage"] for arm in arms]
            common_support = all(coverage == raw_coverages[0] for coverage in raw_coverages[1:])
            if not common_support:
                raise RuntimeError("paper arms were not scored on identical requested support")
            gradient_coverage = {
                (diagnostic["applicable"], diagnostic["valid_neighbor_count"])
                for diagnostic in gradient_diagnostics.values()
            }
            if len(gradient_coverage) != 1:
                raise RuntimeError("paper arms have inconsistent gradient diagnostic coverage")
            gradient_applicable, valid_neighbor_count = next(iter(gradient_coverage))
            cases.append({
                "case_id": str(row["id"]),
                "role": str(row["role"]),
                "dataset": str(row.get("dataset", row.get("domain", ""))),
                "group_id": str(row["group"]),
                "scene_id": str(row.get("scene", row["group"])),
                "match_count": len(matches),
                "prediction_saved_before_gt": True,
                "common_support": {
                    "all_arms_same_depth_support": common_support,
                    **raw_coverages[0],
                },
                "gradient_diagnostic": {
                    "applicable": bool(gradient_applicable),
                    "valid_neighbor_count": int(valid_neighbor_count),
                },
                "arms": {
                    arm: {
                        "status": results[arm].status,
                        "reason": results[arm].reason,
                        "steps_completed": results[arm].steps_completed,
                        "reprojection_before_pixels": results[arm].reprojection_before,
                        "reprojection_after_pixels": results[arm].reprojection_after,
                        "final_loss": results[arm].final_loss,
                        "optimization_seconds": results[arm].elapsed_seconds,
                    }
                    for arm in arms
                },
                "scores": scores,
                "timing_seconds": {
                    "native": native_seconds,
                    "matching": matching_seconds,
                    "case_total": time.perf_counter() - case_started,
                },
                "artifacts": {
                    "input_npz": str(input_path),
                    "native_npz": str(native_path),
                    "source_native_npz": None if source_native_path is None else str(source_native_path),
                    "matches_npz": str(matches_path),
                    "source_matches_npz": None if source_matches_path is None else str(source_matches_path),
                    "predictions_npz": str(predictions_path),
                },
            })

    by_role: dict[str, Any] = {}
    for role in roles:
        role_cases = [case for case in cases if case["role"] == role]
        if not role_cases:
            continue
        per_group, equal_group = _summarize_cases(role_cases, arms)
        by_role[role] = {
            "row_count": len(role_cases),
            "group_ids": sorted({case["group_id"] for case in role_cases}),
            "per_group_means": per_group,
            "equal_group_means": equal_group,
            "paired_equal_group_deltas_vs_native": _paired_deltas(role_cases, arms),
            "common_support": {
                "depth_requested": sum(
                    case["common_support"]["depth_requested"] for case in role_cases
                ),
                "depth_gt_valid": sum(
                    case["common_support"]["depth_gt_valid"] for case in role_cases
                ),
                "depth_scored": sum(
                    case["common_support"]["depth_scored"] for case in role_cases
                ),
                "pose_requested": sum(
                    case["common_support"]["pose_requested"] for case in role_cases
                ),
                "pose_scored": sum(
                    case["common_support"]["pose_scored"] for case in role_cases
                ),
            },
            "gradient_diagnostic_coverage": _gradient_coverage(role_cases),
        }
    fallback_rates = {
        arm: {
            "fallback_cases": sum(case["arms"][arm]["status"] == "fallback" for case in cases),
            "rate": float(np.mean([case["arms"][arm]["status"] == "fallback" for case in cases])),
        }
        for arm in arms if arm != "native"
    }
    per_case_payload = {
        "schema": "correspondence_refinement.cases.v1",
        "scorer": "geometry64-score-v1",
        "metric_units": METRIC_UNITS,
        "cases": cases,
    }
    _write_json(output_path / "per_case_scores.json", per_case_payload)
    report = {
        "schema": "correspondence_refinement.summary.v1",
        "status": "complete",
        "scope": "role-explicit correspondence-refinement paper evaluation",
        "backbone": backbone,
        "roles": list(roles),
        "arms": list(arms),
        "steps": steps,
        "seed": 42,
        "selected_rows": len(cases),
        "selected_ids": [case["case_id"] for case in cases],
        "prediction_inputs": "RGB, calibrated K, frozen native geometry, frozen RGB matches",
        "gt_in_prediction": False,
        "prediction_saved_before_gt": True,
        "metric_units": METRIC_UNITS,
        "by_role": by_role,
        "fallback_rates": fallback_rates,
        "artifacts": {
            "native_directory": str(native_output.resolve()),
            "matches_directory": str(matches_output.resolve()),
            "predictions_directory": str(prediction_output.resolve()),
            "per_case_scores": str((output_path / "per_case_scores.json").resolve()),
        },
        "sources": {
            "matches_directory": None if replay_matches is None else str(replay_matches),
            "native_cache_directory": None if replay_native is None else str(replay_native),
            "native_mode": (
                "cached_replay" if native_model_calls == 0
                else "generated" if native_cache_replays == 0
                else "mixed"
            ),
            "matcher_mode": "live" if live_matching else "cached_replay",
        },
        "cost": {
            "wall_seconds": time.perf_counter() - started,
            "native_seconds": total_native_seconds,
            "matching_seconds": total_matching_seconds,
            "optimization_seconds_by_arm": optimization_seconds,
            "native_model_calls": native_model_calls,
            "native_cache_replays": native_cache_replays,
            "pair_model_calls": total_pair_calls,
            "peak_gpu_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if str(device).startswith("cuda") else 0
            ),
        },
    }
    _write_json(output_path / "summary.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--backbone", choices=("map", "pi3x"), required=True)
    parser.add_argument("--roles", nargs="+", choices=PAPER_ROLES, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--owner", default=str(PROJECT_ROOT))
    parser.add_argument("--matches-dir", required=True)
    parser.add_argument("--native-cache-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = _read_manifest(Path(args.manifest).resolve())
    report = run_paper(
        rows,
        root=args.root,
        output_dir=args.output_dir,
        backbone=args.backbone,
        roles=args.roles,
        arms=args.arms,
        steps=args.steps,
        limit=args.limit,
        device=args.device,
        owner=args.owner,
        matches_dir=args.matches_dir,
        native_cache_dir=args.native_cache_dir,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
