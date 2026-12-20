"""Run the fixed 2x2 scale-transfer diagnostic from frozen DEV caches."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch


HERE = Path(__file__).resolve().parent

import correspondence_probe as _sem
import paper_runner as _paper_runner
import scale_transfer_refinement as _mechanism
from paper_runner import (
    METRIC_UNITS, _as_prediction, _gradient_coverage, _load_inference_inputs,
    _load_native, _load_supervision, _paired_deltas, _read_manifest,
    _select_rows, _summarize_cases, _validate_native, _write_json,
)
from reconstruction_metrics import coherent_metrics
from scale_probe import score_prediction
from scale_transfer_refinement import ARMS, MechanismState, refine_mechanism, replay


COMPACT_FORMAT = "geometryten.revision_r2.scale_transfer.compact.v1"
PAIR_ARMS = {
    "soft": ("soft_joint", "soft_transfer"),
    "centered": ("centered_joint", "centered_transfer"),
}


def save_compact_state(
    path: str | Path,
    state: MechanismState,
    *,
    metadata: Mapping[str, Any],
) -> None:
    payload = dict(metadata)
    payload.update({
        "arm": state.arm,
        "status": state.status,
        "reason": state.reason,
        "steps_completed": state.steps_completed,
        "format": COMPACT_FORMAT,
        "exploratory_development_only": True,
    })
    np.savez_compressed(
        Path(path),
        depth_raw=state.depth_raw.detach().cpu().numpy(),
        pose_raw=state.pose_raw.detach().cpu().numpy(),
        nuisance_raw=state.nuisance_raw.detach().cpu().numpy(),
        nuisance_index=state.nuisance_index.detach().cpu().numpy(),
        c2w=state.c2w.detach().cpu().numpy(),
        metadata_json=np.asarray(json.dumps(payload, sort_keys=True)),
    )


def load_compact_state(path: str | Path) -> tuple[MechanismState, dict[str, Any]]:
    with np.load(Path(path), allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata_json"].item()))
        if metadata.get("format") != COMPACT_FORMAT:
            raise ValueError(f"unsupported compact state format: {metadata.get('format')}")
        state = MechanismState(
            arm=str(metadata["arm"]),
            depth_raw=torch.from_numpy(saved["depth_raw"].copy()),
            pose_raw=torch.from_numpy(saved["pose_raw"].copy()),
            nuisance_raw=torch.from_numpy(saved["nuisance_raw"].copy()),
            nuisance_index=torch.from_numpy(saved["nuisance_index"].copy()).long(),
            c2w=torch.from_numpy(saved["c2w"].copy()),
            status=str(metadata["status"]),
            reason=metadata.get("reason"),
            steps_completed=int(metadata["steps_completed"]),
        )
    return state, metadata


def persist_controls_then_load_supervision(
    compact_dir: str | Path,
    case_id: str,
    native_depth: torch.Tensor,
    controls: Mapping[str, tuple[MechanismState, torch.Tensor, torch.Tensor]],
    *,
    metadata_by_arm: Mapping[str, Mapping[str, Any]],
    load_supervision: Callable[[], Any],
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Path], Any]:
    """Persist and exactly replay every arm before invoking supervision loading."""
    directory = Path(compact_dir)
    replayed = {}
    paths = {}
    for arm, (state, in_memory_depth, in_memory_pose) in controls.items():
        path = (directory / f"{case_id}__{arm}.npz").resolve()
        save_compact_state(path, state, metadata=metadata_by_arm[arm])
        restored, _ = load_compact_state(path)
        replay_depth, replay_pose = replay(native_depth, restored)
        if not torch.equal(replay_depth.detach().cpu(), in_memory_depth.detach().cpu()):
            raise RuntimeError(f"compact depth replay mismatch for {case_id}/{arm}")
        if not torch.equal(replay_pose.detach().cpu(), in_memory_pose.detach().cpu()):
            raise RuntimeError(f"compact pose replay mismatch for {case_id}/{arm}")
        replayed[arm] = (replay_depth, replay_pose)
        paths[arm] = path
    return replayed, paths, load_supervision()


def _camera_score_tuple(scores: Mapping[str, Any] | None):
    if scores is None:
        return None
    return (
        scores.get("raw", {}).get("pose_rotation_deg"),
        scores.get("raw", {}).get("pose_raw_translation_m"),
        scores.get("one_window_aligned", {}).get("pose_scale_aligned_translation_m"),
    )


def _transfer_pair_receipt(
    joint_control,
    transfer_control,
    joint_scores: Mapping[str, Any] | None = None,
    transfer_scores: Mapping[str, Any] | None = None,
) -> dict:
    applicable = (
        joint_control.geometry.status == "complete"
        and transfer_control.geometry.status == "complete"
    )
    tensor_exact = torch.equal(
        joint_control.geometry.c2w.detach().cpu(),
        transfer_control.geometry.c2w.detach().cpu(),
    )
    score_exact = (
        None if joint_scores is None or transfer_scores is None
        else _camera_score_tuple(joint_scores) == _camera_score_tuple(transfer_scores)
    )
    if applicable and not tensor_exact:
        raise RuntimeError("successful transfer pair camera tensor mismatch")
    if applicable and score_exact is False:
        raise RuntimeError("successful transfer pair camera score mismatch")
    return {
        "applicable": applicable,
        "reason": None if applicable else "fallback_pair",
        "camera_tensor_exact": tensor_exact,
        "camera_scores_exact": score_exact,
    }


def _summarize_pair_receipts(receipts: Sequence[Mapping[str, Mapping]]) -> dict:
    summary = {}
    for pair_name in PAIR_ARMS:
        pair_receipts = [receipt[pair_name] for receipt in receipts]
        successful = [receipt for receipt in pair_receipts if receipt["applicable"]]
        summary[pair_name] = {
            "requested_pairs": len(pair_receipts),
            "applicable_success_pairs": len(successful),
            "fallback_pairs": len(pair_receipts) - len(successful),
            "all_successful_camera_tensors_exact": all(
                receipt["camera_tensor_exact"] for receipt in successful
            ),
            "all_successful_camera_scores_exact": all(
                receipt["camera_scores_exact"] for receipt in successful
            ),
        }
    return summary


def _json_numbers(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_numbers(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def run_mechanisms(
    rows: Sequence[Mapping[str, Any]],
    *,
    root: str | Path,
    output_dir: str | Path,
    backbone: str,
    roles: Sequence[str],
    matches_dir: str | Path,
    native_cache_dir: str | Path,
    arms: Sequence[str] = ARMS,
    steps: int = 320,
    limit: int | None = None,
    device: str = "cuda",
    deterministic_algorithms: bool = True,
) -> dict[str, Any]:
    if backbone not in ("map", "pi3x"):
        raise ValueError("backbone must be map or pi3x")
    if tuple(roles) != ("DEV",):
        raise ValueError("NativeRefine R2 scale-transfer mechanisms are restricted to role DEV")
    if tuple(arms) != tuple(dict.fromkeys(arms)) or any(arm not in ARMS for arm in arms):
        raise ValueError(f"arms must be unique members of {ARMS}")
    if tuple(arms) != ARMS:
        raise ValueError("scale-transfer runner requires all four frozen arms")
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if deterministic_algorithms:
        if torch.device(device).type == "cuda" and os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG"
        ) not in (":4096:8", ":16:8"):
            raise RuntimeError(
                "deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8"
            )
        torch.use_deterministic_algorithms(True)

    selected = _select_rows(rows, roles, limit)
    root_path = Path(root).resolve()
    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=False)
    compact_dir = output_path / "compact"
    compact_dir.mkdir()
    native_dir = Path(native_cache_dir).resolve()
    match_dir = Path(matches_dir).resolve()
    started = time.perf_counter()
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cases = []
    optimization_seconds = {arm: 0.0 for arm in arms}

    for position, row in enumerate(selected, start=1):
        case_started = time.perf_counter()
        case_id = str(row["id"])
        print(f"[case {position}/{len(selected)}] DEV {case_id}", flush=True)
        rgb, intrinsics, input_path = _load_inference_inputs(row, root_path)
        native_path = (native_dir / f"{case_id}.npz").resolve()
        matches_path = (match_dir / f"{case_id}.npz").resolve()
        if not native_path.is_file():
            raise FileNotFoundError(f"missing frozen native cache: {native_path}")
        if not matches_path.is_file():
            raise FileNotFoundError(f"missing frozen match cache: {matches_path}")
        native = _load_native(native_path)
        _validate_native(native, rgb)
        matches = _sem.load_matches(matches_path)
        rgb_device = rgb.to(device)

        controls = {}
        for arm in arms:
            control = refine_mechanism(
                native.depth_z, native.c2w, intrinsics, rgb_device,
                matches, arm, device, steps,
            )
            controls[arm] = control
            optimization_seconds[arm] += control.geometry.elapsed_seconds

        # Tensor equality is checked before any supervision is opened.
        for joint_arm, transfer_arm in PAIR_ARMS.values():
            _transfer_pair_receipt(controls[joint_arm], controls[transfer_arm])

        common_metadata = {
            "case_id": case_id,
            "role": "DEV",
            "backbone": backbone,
            "match_count": len(matches),
            "native_cache_npz": str(native_path),
            "matches_npz": str(matches_path),
            "input_npz": str(input_path),
        }
        metadata_by_arm = {
            arm: {
                **common_metadata,
                "stage1_steps": steps,
                "stage1_steps_completed": controls[arm].diagnostics[
                    "stage1_steps_completed"
                ],
                "refit_steps_requested": controls[arm].diagnostics[
                    "refit_steps_requested"
                ],
                "refit_steps_completed": controls[arm].diagnostics[
                    "refit_steps_completed"
                ],
                "nuisance_centered": controls[arm].diagnostics["nuisance_centered"],
                "fallback_stage": controls[arm].diagnostics["fallback_stage"],
            }
            for arm in arms
        }
        replayed_tensors, compact_path_objects, supervision = (
            persist_controls_then_load_supervision(
                compact_dir,
                case_id,
                native.depth_z.to(device),
                {
                    arm: (
                        control.state,
                        control.geometry.depth_z,
                        control.geometry.c2w,
                    )
                    for arm, control in controls.items()
                },
                metadata_by_arm=metadata_by_arm,
                load_supervision=lambda: _load_supervision(row, root_path),
            )
        )
        replayed = {}
        for arm, control in controls.items():
            replay_depth, replay_pose = replayed_tensors[arm]
            geometry = control.geometry
            replayed[arm] = _as_prediction(
                _sem.OptimizationResult(
                    replay_depth,
                    replay_pose,
                    geometry.status,
                    geometry.reason,
                    geometry.steps_completed,
                    geometry.reprojection_before,
                    geometry.reprojection_after,
                    geometry.final_loss,
                    geometry.elapsed_seconds,
                ),
                native,
            )
        compact_paths = {arm: str(path) for arm, path in compact_path_objects.items()}

        predictions = {"native": native, **replayed}
        scores = {
            name: score_prediction(prediction, supervision)
            for name, prediction in predictions.items()
        }
        coherent = {
            name: coherent_metrics(
                prediction.depth_z.detach().cpu().numpy(),
                prediction.c2w.detach().cpu().numpy(),
                intrinsics.detach().cpu().numpy(),
                supervision.depth_z,
                supervision.c2w,
                supervision.valid,
            )
            for name, prediction in predictions.items()
        }
        gradient_diagnostics = {
            name: _sem.gradient_diagnostic(prediction.depth_z, supervision)
            for name, prediction in predictions.items()
        }
        for name, diagnostic in gradient_diagnostics.items():
            scores[name]["valid_neighbor_log_gradient_mae"] = diagnostic[
                "valid_neighbor_log_gradient_mae"
            ]
        coverages = [scores[name]["raw"]["coverage"] for name in predictions]
        if not all(coverage == coverages[0] for coverage in coverages[1:]):
            raise RuntimeError("mechanism arms were not scored on common support")
        gradient_coverage = {
            (value["applicable"], value["valid_neighbor_count"])
            for value in gradient_diagnostics.values()
        }
        if len(gradient_coverage) != 1:
            raise RuntimeError("mechanism arms have inconsistent gradient coverage")
        applicable, neighbor_count = next(iter(gradient_coverage))
        pair_receipts = {
            pair_name: _transfer_pair_receipt(
                controls[joint_arm], controls[transfer_arm],
                scores[joint_arm], scores[transfer_arm],
            )
            for pair_name, (joint_arm, transfer_arm) in PAIR_ARMS.items()
        }
        cases.append({
            "case_id": case_id,
            "input_id": case_id,
            "role": "DEV",
            "dataset": str(row.get("dataset", row.get("domain", ""))),
            "group_id": str(row["group"]),
            "scene_id": str(row.get("scene", row["group"])),
            "match_count": len(matches),
            "prediction_saved_before_gt": True,
            "compact_replay_exact_before_gt": True,
            "common_support": {"all_arms_same_depth_support": True, **coverages[0]},
            "gradient_diagnostic": {
                "applicable": bool(applicable),
                "valid_neighbor_count": int(neighbor_count),
            },
            "transfer_pair_exactness": pair_receipts,
            "arms": {
                arm: {
                    "status": controls[arm].geometry.status,
                    "fallback": controls[arm].geometry.status == "fallback",
                    "reason": controls[arm].geometry.reason,
                    "steps_completed": controls[arm].geometry.steps_completed,
                    "stage1_steps_completed": controls[arm].diagnostics[
                        "stage1_steps_completed"
                    ],
                    "refit_steps_requested": controls[arm].diagnostics[
                        "refit_steps_requested"
                    ],
                    "refit_steps_completed": controls[arm].diagnostics[
                        "refit_steps_completed"
                    ],
                    "fallback_stage": controls[arm].diagnostics["fallback_stage"],
                    "reprojection_before_pixels": controls[arm].geometry.reprojection_before,
                    "reprojection_after_pixels": controls[arm].geometry.reprojection_after,
                    "emitted_reprojection_after_pixels": controls[arm].diagnostics[
                        "emitted_reprojection_after_pixels"
                    ],
                    "latent_reprojection_after_pixels": controls[arm].diagnostics[
                        "latent_reprojection_after_pixels"
                    ],
                    "final_loss": controls[arm].geometry.final_loss,
                    "optimization_seconds": controls[arm].geometry.elapsed_seconds,
                    "diagnostics": controls[arm].diagnostics,
                }
                for arm in arms
            },
            "scores": scores,
            "coherent_metrics": coherent,
            "timing_seconds": {"case_total": time.perf_counter() - case_started},
            "artifacts": {
                "input_npz": str(input_path),
                "native_cache_npz": str(native_path),
                "matches_npz": str(matches_path),
                "compact_states": compact_paths,
            },
        })

    report_arms = ("native", *arms)
    per_group, equal_group = _summarize_cases(cases, report_arms)
    coherent_keys = tuple(next(iter(cases[0]["coherent_metrics"].values())).keys())
    coherent_equal_group = {}
    groups = sorted({case["group_id"] for case in cases})
    for arm in report_arms:
        coherent_equal_group[arm] = {}
        for key in coherent_keys:
            group_means = []
            for group in groups:
                values = [
                    case["coherent_metrics"][arm][key]
                    for case in cases
                    if case["group_id"] == group
                    and case["coherent_metrics"][arm][key] is not None
                ]
                if values:
                    group_means.append(float(np.mean(values)))
            coherent_equal_group[arm][key] = (
                float(np.mean(group_means)) if group_means else None
            )

    per_case_path = output_path / "per_case_scores.json"
    _write_json(per_case_path, _json_numbers({
        "schema": "geometryten.revision_r2.scale_transfer.cases.v1",
        "metric_units": METRIC_UNITS,
        "exploratory_development_only": True,
        "cases": cases,
    }))
    refit_steps = {
        arm: (_mechanism.REFIT_STEPS if arm.endswith("transfer") else 0)
        for arm in arms
    }
    report = {
        "schema": "geometryten.revision_r2.scale_transfer.summary.v1",
        "status": "complete",
        "exploratory_development_only": True,
        "backbone": backbone,
        "roles": ["DEV"],
        "arms": list(arms),
        "steps": steps,
        "stage1_steps": steps,
        "refit_steps_by_arm": refit_steps,
        "selected_rows": len(cases),
        "selected_ids": [case["case_id"] for case in cases],
        "deterministic_algorithms_requested": deterministic_algorithms,
        "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "prediction_inputs": "RGB, calibrated K, frozen native geometry, frozen RGB matches",
        "gt_in_prediction": False,
        "compact_replay_exact_before_gt": True,
        "transfer_pair_exactness_summary": _summarize_pair_receipts([
            case["transfer_pair_exactness"] for case in cases
        ]),
        "stage_interpretation": (
            "Transfer arms freeze stage1 camera tensors and refit persistent dense depth only; "
            "stage1 latent nuisance is not jointly optimized after refit."
        ),
        "module_sources": {
            "scale_transfer_runner": str(Path(__file__).resolve()),
            "scale_transfer_refinement": str(Path(_mechanism.__file__).resolve()),
            "prior_geometry_refinement": str(Path(_mechanism._prior.__file__).resolve()),
            "mechanism_refinement": str(Path(_mechanism._parent.__file__).resolve()),
            "correspondence_probe": str(Path(_sem.__file__).resolve()),
            "paper_runner": str(Path(_paper_runner.__file__).resolve()),
        },
        "by_role": {
            "DEV": {
                "row_count": len(cases),
                "input_ids": [case["case_id"] for case in cases],
                "group_ids": groups,
                "per_group_means": per_group,
                "equal_group_means": equal_group,
                "paired_equal_group_deltas_vs_native": _paired_deltas(cases, report_arms),
                "coherent_equal_group_means": coherent_equal_group,
                "gradient_diagnostic_coverage": _gradient_coverage(cases),
            },
        },
        "cost": {
            "wall_seconds": time.perf_counter() - started,
            "optimization_seconds_by_arm": optimization_seconds,
            "native_model_calls": 0,
            "pair_model_calls": 0,
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device))
            if torch.device(device).type == "cuda" else 0,
        },
        "artifacts": {
            "compact_directory": str(compact_dir.resolve()),
            "per_case_scores": str(per_case_path.resolve()),
        },
        "sources": {
            "native_cache_directory": str(native_dir),
            "matches_directory": str(match_dir),
            "native_mode": "cached_replay",
            "matcher_mode": "cached_replay",
        },
    }
    _write_json(output_path / "summary.json", _json_numbers(report))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--backbone", choices=("map", "pi3x"), required=True)
    parser.add_argument("--roles", nargs="+", choices=("DEV",), required=True)
    parser.add_argument("--matches-dir", required=True)
    parser.add_argument("--native-cache-dir", required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(deterministic_algorithms=True)
    parser.add_argument(
        "--nondeterministic",
        action="store_false",
        dest="deterministic_algorithms",
        help="diagnostic override; deterministic mode is the default",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = _read_manifest(Path(args.manifest).resolve())
    report = run_mechanisms(
        rows,
        root=args.root,
        output_dir=args.output_dir,
        backbone=args.backbone,
        roles=args.roles,
        matches_dir=args.matches_dir,
        native_cache_dir=args.native_cache_dir,
        arms=args.arms,
        steps=args.steps,
        limit=args.limit,
        device=args.device,
        deterministic_algorithms=args.deterministic_algorithms,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
