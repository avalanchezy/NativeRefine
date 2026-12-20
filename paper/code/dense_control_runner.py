"""Evaluate matched BA/candidate dense controls from frozen cache cohorts."""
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

import dense_controls as _controls
import scale_transfer_runner as _scale_runner
from dense_controls import compose_native_depth, refit_native_start
from paper_runner import (
    METRIC_UNITS, _as_prediction, _gradient_coverage, _load_inference_inputs,
    _load_native, _load_supervision, _paired_deltas, _select_rows,
    _summarize_cases, _validate_native, _write_json,
)
from reconstruction_metrics import coherent_metrics
from scale_probe import score_prediction


METHODS = (
    "ba_native_depth",
    "ba_native_refit",
    "candidate_native_depth",
    "candidate_native_refit",
    "candidate_warm_transfer",
)
ROLES = ("DEV", "CAL", "TEST_NEW")
COMPACT_FORMAT = "geometryten.revision_r2.dense_controls.compact.v1"
DEPTH_MODES = ("native", "bounded_refit")
DEFAULT_PHASES = {
    "DEV": "development",
    "CAL": "previously_observed",
    "TEST_NEW": "previously_observed",
}


def _evaluation_phase(row: Mapping[str, Any]) -> str:
    role = str(row["role"])
    phase = str(row.get("evaluation_phase", DEFAULT_PHASES[role]))
    allowed = {
        "DEV": {"development"},
        "CAL": {"previously_observed"},
        "TEST_NEW": {"previously_observed", "fresh_frozen"},
    }[role]
    if phase not in allowed:
        raise ValueError(f"evaluation phase {phase!r} is invalid for role {role}")
    return phase


def _json_numbers(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_numbers(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def save_compact_control(
    path: str | Path,
    state: _controls.MechanismState,
    *,
    depth_mode: str,
    method: str,
    metadata: Mapping[str, Any],
) -> None:
    """Save the reusable bounded state without materializing dense geometry."""
    if depth_mode not in DEPTH_MODES:
        raise ValueError(f"depth_mode must be one of {DEPTH_MODES}")
    payload = dict(metadata)
    payload.update({
        "format": COMPACT_FORMAT,
        "method": method,
        "depth_mode": depth_mode,
        "state_arm": state.arm,
        "status": state.status,
        "reason": state.reason,
        "steps_completed": state.steps_completed,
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


def load_compact_control(
    path: str | Path,
) -> tuple[_controls.MechanismState, str, dict[str, Any]]:
    with np.load(Path(path), allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata_json"].item()))
        if metadata.get("format") != COMPACT_FORMAT:
            raise ValueError(f"unsupported dense-control compact format: {metadata.get('format')}")
        mode = str(metadata["depth_mode"])
        if mode not in DEPTH_MODES:
            raise ValueError(f"unsupported depth mode: {mode}")
        state = _controls.MechanismState(
            arm=str(metadata["state_arm"]),
            depth_raw=torch.from_numpy(saved["depth_raw"].copy()),
            pose_raw=torch.from_numpy(saved["pose_raw"].copy()),
            nuisance_raw=torch.from_numpy(saved["nuisance_raw"].copy()),
            nuisance_index=torch.from_numpy(saved["nuisance_index"].copy()).long(),
            c2w=torch.from_numpy(saved["c2w"].copy()),
            status=str(metadata["status"]),
            reason=metadata.get("reason"),
            steps_completed=int(metadata["steps_completed"]),
        )
    return state, mode, metadata


def replay_compact_control(
    native_depth: torch.Tensor,
    state: _controls.MechanismState,
    depth_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if depth_mode == "native":
        return _controls._sem._batched_depth(native_depth).clone(), state.c2w.to(native_depth.device)
    if depth_mode == "bounded_refit":
        return _controls._scale.replay(native_depth, state)
    raise ValueError(f"unsupported depth mode: {depth_mode}")


def _compact_format(path: Path) -> str | None:
    with np.load(path, allow_pickle=False) as saved:
        if "metadata_json" not in saved:
            return None
        return json.loads(str(saved["metadata_json"].item())).get("format")


def load_candidate_control(
    path: str | Path,
    *,
    case_id: str,
    role: str,
    evaluation_phase: str | None = None,
) -> tuple[_controls.MechanismState, str, dict[str, Any]]:
    """Load honest-phase compacts, plus frozen legacy DEV candidates."""
    source = Path(path)
    if _compact_format(source) == COMPACT_FORMAT:
        state, mode, metadata = load_compact_control(source)
        if metadata.get("method") != "centered_transfer":
            raise ValueError("candidate compact method must be centered_transfer")
        if metadata.get("case_id") != case_id:
            raise ValueError(f"candidate case mismatch for {case_id}")
        if metadata.get("role") != role:
            raise ValueError(f"candidate role mismatch for {case_id}")
        if evaluation_phase is not None and metadata.get("evaluation_phase") != evaluation_phase:
            raise ValueError(f"candidate evaluation phase mismatch for {case_id}")
        if not metadata.get("source_identity"):
            raise ValueError("candidate compact requires source_identity")
        if state.arm != "centered_transfer":
            raise ValueError("candidate state arm must be centered_transfer")
        if state.status == "complete" and mode != "bounded_refit":
            raise ValueError("completed candidate must use bounded_refit depth mode")
        return state, mode, metadata

    if role != "DEV":
        raise ValueError("legacy candidate compact is DEV-only")
    state, metadata = _scale_runner.load_compact_state(source)
    if state.arm != "centered_transfer" or metadata.get("arm") != "centered_transfer":
        raise ValueError("legacy candidate compact must be centered_transfer")
    if metadata.get("case_id") != case_id:
        raise ValueError(f"candidate case mismatch for {case_id}")
    if metadata.get("role") != "DEV":
        raise ValueError(f"candidate role mismatch for {case_id}")
    return state, "bounded_refit", metadata


def _load_ba_source(
    path: Path, *, case_id: str, role: str,
) -> tuple[torch.Tensor, str, str | None, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as saved:
        if "c2w" not in saved:
            raise ValueError(f"BA prediction {path} has no c2w state")
        c2w = torch.from_numpy(saved["c2w"].copy())
        metadata = (
            json.loads(str(saved["metadata_json"].item()))
            if "metadata_json" in saved else {}
        )
    if metadata.get("case_id", case_id) != case_id:
        raise ValueError(f"BA case mismatch for {case_id}")
    if metadata.get("role", role) != role:
        raise ValueError(f"BA role mismatch for {case_id}")
    status = str(metadata.get("source_status", "complete"))
    reason = metadata.get("source_reason")
    return c2w, status, reason, metadata


def _preflight_sources(
    selected: Sequence[Mapping[str, Any]],
    *,
    native_dir: Path,
    matches_dir: Path,
    ba_dir: Path,
    candidate_dir: Path,
) -> dict[str, dict[str, Any]]:
    ids = [str(row["id"]) for row in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("selected manifest rows contain duplicate IDs")
    resolved = {}
    for row in selected:
        case_id, role = str(row["id"]), str(row["role"])
        evaluation_phase = _evaluation_phase(row)
        paths = {
            "native": (native_dir / f"{case_id}.npz").resolve(),
            "matches": (matches_dir / f"{case_id}.npz").resolve(),
            "ba": (ba_dir / f"{case_id}.npz").resolve(),
            "candidate": (candidate_dir / f"{case_id}__centered_transfer.npz").resolve(),
        }
        for kind, path in paths.items():
            if not path.is_file():
                label = "candidate" if kind == "candidate" else kind
                raise FileNotFoundError(f"missing frozen {label} ID {case_id}: {path}")
        candidate_state, candidate_mode, candidate_metadata = load_candidate_control(
            paths["candidate"], case_id=case_id, role=role,
            evaluation_phase=evaluation_phase,
        )
        ba_c2w, ba_status, ba_reason, ba_metadata = _load_ba_source(
            paths["ba"], case_id=case_id, role=role,
        )
        resolved[case_id] = {
            "paths": paths,
            "candidate_state": candidate_state,
            "candidate_mode": candidate_mode,
            "candidate_metadata": candidate_metadata,
            "ba_c2w": ba_c2w,
            "ba_status": ba_status,
            "ba_reason": ba_reason,
            "ba_metadata": ba_metadata,
            "evaluation_phase": evaluation_phase,
        }
    return resolved


def persist_controls_then_load_supervision(
    compact_dir: str | Path,
    case_id: str,
    native_depth: torch.Tensor,
    controls: Mapping[str, tuple[_controls.MechanismResult, str]],
    *,
    metadata_by_method: Mapping[str, Mapping[str, Any]],
    load_supervision: Callable[[], Any],
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Path], Any]:
    """Persist and exactly replay all five controls before the GT boundary."""
    directory = Path(compact_dir)
    replayed, paths = {}, {}
    for method in METHODS:
        result, mode = controls[method]
        path = (directory / f"{case_id}__{method}.npz").resolve()
        save_compact_control(
            path, result.state, depth_mode=mode, method=method,
            metadata=metadata_by_method[method],
        )
        state, loaded_mode, _ = load_compact_control(path)
        replay_depth, replay_pose = replay_compact_control(native_depth, state, loaded_mode)
        if not torch.equal(replay_depth.detach().cpu(), result.geometry.depth_z.detach().cpu()):
            raise RuntimeError(f"compact depth replay mismatch for {case_id}/{method}")
        if not torch.equal(replay_pose.detach().cpu(), result.geometry.c2w.detach().cpu()):
            raise RuntimeError(f"compact camera replay mismatch for {case_id}/{method}")
        replayed[method] = replay_depth, replay_pose
        paths[method] = path
    return replayed, paths, load_supervision()


def _camera_score_tuple(scores: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    return (
        scores["raw"].get("pose_rotation_deg"),
        scores["raw"].get("pose_raw_translation_m"),
        scores["one_window_aligned"].get("pose_scale_aligned_translation_m"),
    )


def _camera_pair_receipt(
    direct: _controls.MechanismResult,
    refit: _controls.MechanismResult,
    direct_scores: Mapping[str, Any],
    refit_scores: Mapping[str, Any],
) -> dict[str, Any]:
    applicable = direct.geometry.status == refit.geometry.status == "complete"
    tensor_exact = torch.equal(direct.geometry.c2w, refit.geometry.c2w)
    scores_exact = _camera_score_tuple(direct_scores) == _camera_score_tuple(refit_scores)
    if applicable and not tensor_exact:
        raise RuntimeError("successful native-depth/refit camera tensor mismatch")
    if applicable and not scores_exact:
        raise RuntimeError("successful native-depth/refit camera score mismatch")
    return {
        "applicable": applicable,
        "reason": None if applicable else "native_fallback_pair",
        "camera_tensor_exact": tensor_exact,
        "camera_scores_exact": scores_exact,
    }


def _warm_result(
    native_depth: torch.Tensor,
    state: _controls.MechanismState,
    mode: str,
) -> _controls.MechanismResult:
    depth, c2w = replay_compact_control(native_depth, state, mode)
    geometry = _controls._sem.OptimizationResult(
        depth, c2w, state.status, state.reason, state.steps_completed,
        None, None, None, 0.0,
    )
    return _controls.MechanismResult(geometry, state, {
        "arm": "candidate_warm_transfer",
        "camera_source": "centered_transfer_camera",
        "persistent_depth_reference": "native_depth",
        "native_start_depth_initialization": False,
        "camera_optimization": False,
        "fallback_stage": "candidate_source" if state.status != "complete" else None,
        "refit_steps_completed": 80 if state.status == "complete" else 0,
        "compact_source_replay": True,
    })


def _coherent_equal_group(cases: Sequence[Mapping[str, Any]], methods: Sequence[str]) -> dict:
    groups = sorted({case["group_id"] for case in cases})
    keys = tuple(next(iter(cases[0]["coherent_metrics"].values())).keys())
    result = {}
    for method in methods:
        result[method] = {}
        for key in keys:
            group_means = []
            for group in groups:
                values = [
                    case["coherent_metrics"][method][key] for case in cases
                    if case["group_id"] == group
                    and case["coherent_metrics"][method][key] is not None
                ]
                if values:
                    group_means.append(float(np.mean(values)))
            result[method][key] = float(np.mean(group_means)) if group_means else None
    return result


def run_dense_controls(
    rows: Sequence[Mapping[str, Any]],
    *,
    root: str | Path,
    output_dir: str | Path,
    backbone: str,
    roles: Sequence[str],
    native_cache_dir: str | Path,
    matches_dir: str | Path,
    ba_predictions_dir: str | Path,
    candidate_compact_dir: str | Path,
    device: str = "cuda",
    deterministic_algorithms: bool = True,
) -> dict[str, Any]:
    if backbone not in ("map", "pi3x"):
        raise ValueError("backbone must be map or pi3x")
    if not roles or any(role not in ROLES for role in roles):
        raise ValueError(f"roles must be explicit members of {ROLES}")
    selected = _select_rows(rows, roles, None)
    root_path = Path(root).resolve()
    native_dir = Path(native_cache_dir).resolve()
    match_dir = Path(matches_dir).resolve()
    ba_dir = Path(ba_predictions_dir).resolve()
    candidate_dir = Path(candidate_compact_dir).resolve()
    frozen = _preflight_sources(
        selected, native_dir=native_dir, matches_dir=match_dir,
        ba_dir=ba_dir, candidate_dir=candidate_dir,
    )
    if deterministic_algorithms:
        if torch.device(device).type == "cuda" and os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG"
        ) not in (":4096:8", ":16:8"):
            raise RuntimeError("deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
        torch.use_deterministic_algorithms(True)

    output_path = Path(output_dir).resolve()
    output_path.mkdir(parents=True, exist_ok=False)
    compact_dir = output_path / "compact"
    compact_dir.mkdir()
    started = time.perf_counter()
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cases = []
    optimization_seconds = {method: 0.0 for method in METHODS}

    for position, row in enumerate(selected, start=1):
        case_started = time.perf_counter()
        case_id, role = str(row["id"]), str(row["role"])
        print(f"[case {position}/{len(selected)}] {role} {case_id}", flush=True)
        source = frozen[case_id]
        rgb, intrinsics, input_path = _load_inference_inputs(row, root_path)
        native = _load_native(source["paths"]["native"])
        _validate_native(native, rgb)
        matches = _controls._sem.load_matches(source["paths"]["matches"])
        candidate_state = source["candidate_state"]
        candidate_status, candidate_reason = candidate_state.status, candidate_state.reason
        replay_native_depth = native.depth_z.to(device)

        controls = {
            "ba_native_depth": (
                compose_native_depth(
                    native.depth_z, native.c2w, source["ba_c2w"], matches,
                    arm="ba_native_depth", camera_source="proper_ba",
                    source_status=source["ba_status"], source_reason=source["ba_reason"],
                    device=device,
                ),
                "native",
            ),
            "ba_native_refit": (
                refit_native_start(
                    native.depth_z, native.c2w, source["ba_c2w"], intrinsics,
                    rgb.to(device), matches, arm="ba_native_refit", camera_source="proper_ba",
                    source_status=source["ba_status"], source_reason=source["ba_reason"],
                    device=device,
                ),
                "bounded_refit",
            ),
            "candidate_native_depth": (
                compose_native_depth(
                    native.depth_z, native.c2w, candidate_state.c2w, matches,
                    arm="candidate_native_depth", camera_source="centered_transfer_camera",
                    source_status=candidate_status, source_reason=candidate_reason, device=device,
                ),
                "native",
            ),
            "candidate_native_refit": (
                refit_native_start(
                    native.depth_z, native.c2w, candidate_state.c2w, intrinsics,
                    rgb.to(device), matches, arm="candidate_native_refit",
                    camera_source="centered_transfer_camera", source_status=candidate_status,
                    source_reason=candidate_reason, device=device,
                ),
                "bounded_refit",
            ),
            "candidate_warm_transfer": (
                _warm_result(replay_native_depth, candidate_state, source["candidate_mode"]),
                source["candidate_mode"],
            ),
        }
        for method, (result, _) in controls.items():
            optimization_seconds[method] += result.geometry.elapsed_seconds

        common_metadata = {
            "case_id": case_id,
            "role": role,
            "evaluation_phase": source["evaluation_phase"],
            "backbone": backbone,
            "group_id": str(row["group"]),
            "match_count": len(matches),
            "source_identity": "matched_dense_control",
            "native_cache_npz": str(source["paths"]["native"]),
            "matches_npz": str(source["paths"]["matches"]),
            "ba_prediction_npz": str(source["paths"]["ba"]),
            "candidate_compact_npz": str(source["paths"]["candidate"]),
        }
        metadata_by_method = {
            method: {
                **common_metadata,
                "control_source": result.diagnostics["camera_source"],
                "native_start_depth_initialization": result.diagnostics.get(
                    "native_start_depth_initialization"
                ),
            }
            for method, (result, _) in controls.items()
        }
        replayed_tensors, compact_paths, supervision = persist_controls_then_load_supervision(
            compact_dir, case_id, replay_native_depth, controls,
            metadata_by_method=metadata_by_method,
            load_supervision=lambda: _load_supervision(row, root_path),
        )
        predictions = {"native": native}
        for method, (result, _) in controls.items():
            depth, c2w = replayed_tensors[method]
            predictions[method] = _as_prediction(
                _controls._sem.OptimizationResult(
                    depth, c2w, result.geometry.status, result.geometry.reason,
                    result.geometry.steps_completed, result.geometry.reprojection_before,
                    result.geometry.reprojection_after, result.geometry.final_loss,
                    result.geometry.elapsed_seconds,
                ),
                native,
            )

        scores = {method: score_prediction(prediction, supervision) for method, prediction in predictions.items()}
        coherent = {
            method: coherent_metrics(
                prediction.depth_z.detach().cpu().numpy(),
                prediction.c2w.detach().cpu().numpy(),
                intrinsics.detach().cpu().numpy(), supervision.depth_z,
                supervision.c2w, supervision.valid,
            )
            for method, prediction in predictions.items()
        }
        gradients = {
            method: _controls._sem.gradient_diagnostic(prediction.depth_z, supervision)
            for method, prediction in predictions.items()
        }
        for method, diagnostic in gradients.items():
            scores[method]["valid_neighbor_log_gradient_mae"] = diagnostic[
                "valid_neighbor_log_gradient_mae"
            ]
        coverages = [scores[method]["raw"]["coverage"] for method in predictions]
        if not all(coverage == coverages[0] for coverage in coverages[1:]):
            raise RuntimeError("dense controls were not scored on common support")
        gradient_coverage = {
            (value["applicable"], value["valid_neighbor_count"])
            for value in gradients.values()
        }
        if len(gradient_coverage) != 1:
            raise RuntimeError("dense controls have inconsistent gradient coverage")
        gradient_applicable, neighbor_count = next(iter(gradient_coverage))
        receipts = {
            "ba": _camera_pair_receipt(
                controls["ba_native_depth"][0], controls["ba_native_refit"][0],
                scores["ba_native_depth"], scores["ba_native_refit"],
            ),
            "candidate": _camera_pair_receipt(
                controls["candidate_native_depth"][0], controls["candidate_native_refit"][0],
                scores["candidate_native_depth"], scores["candidate_native_refit"],
            ),
        }
        cases.append({
            "case_id": case_id,
            "input_id": case_id,
            "role": role,
            "evaluation_phase": source["evaluation_phase"],
            "dataset": str(row.get("dataset", row.get("domain", ""))),
            "group_id": str(row["group"]),
            "scene_id": str(row.get("scene", row["group"])),
            "match_count": len(matches),
            "prediction_saved_before_gt": True,
            "compact_replay_exact_before_gt": True,
            "common_support": {"all_arms_same_depth_support": True, **coverages[0]},
            "gradient_diagnostic": {
                "applicable": bool(gradient_applicable),
                "valid_neighbor_count": int(neighbor_count),
            },
            "camera_pair_receipts": receipts,
            "arms": {
                method: {
                    "status": result.geometry.status,
                    "fallback": result.geometry.status == "fallback",
                    "reason": result.geometry.reason,
                    "steps_completed": result.geometry.steps_completed,
                    "refit_steps_completed": result.diagnostics.get("refit_steps_completed", 0),
                    "fallback_stage": result.diagnostics.get("fallback_stage"),
                    "optimization_seconds": result.geometry.elapsed_seconds,
                    "diagnostics": result.diagnostics,
                }
                for method, (result, _) in controls.items()
            },
            "scores": scores,
            "coherent_metrics": coherent,
            "timing_seconds": {"case_total": time.perf_counter() - case_started},
            "artifacts": {
                "input_npz": str(input_path),
                "native_cache_npz": str(source["paths"]["native"]),
                "matches_npz": str(source["paths"]["matches"]),
                "ba_prediction_npz": str(source["paths"]["ba"]),
                "candidate_source_compact_npz": str(source["paths"]["candidate"]),
                "compact_states": {method: str(path) for method, path in compact_paths.items()},
            },
        })

    report_methods = ("native", *METHODS)
    by_role = {}
    for role in roles:
        role_cases = [case for case in cases if case["role"] == role]
        if not role_cases:
            continue
        per_group, equal_group = _summarize_cases(role_cases, report_methods)
        by_role[role] = {
            "row_count": len(role_cases),
            "input_ids": [case["case_id"] for case in role_cases],
            "group_ids": sorted({case["group_id"] for case in role_cases}),
            "per_group_means": per_group,
            "equal_group_means": equal_group,
            "paired_equal_group_deltas_vs_native": _paired_deltas(role_cases, report_methods),
            "coherent_equal_group_means": _coherent_equal_group(role_cases, report_methods),
            "gradient_diagnostic_coverage": _gradient_coverage(role_cases),
        }
    fallback_by_method = {
        method: sum(case["arms"][method]["fallback"] for case in cases)
        for method in METHODS
    }
    per_case_path = output_path / "per_case_scores.json"
    _write_json(per_case_path, _json_numbers({
        "schema": "geometryten.revision_r2.dense_controls.cases.v1",
        "metric_units": METRIC_UNITS,
        "roles": list(roles),
        "cases": cases,
    }))
    report = {
        "schema": "geometryten.revision_r2.dense_controls.summary.v1",
        "status": "complete",
        "backbone": backbone,
        "roles": list(roles),
        "evaluation_phases": sorted({case["evaluation_phase"] for case in cases}),
        "methods": list(METHODS),
        "selected_rows": len(cases),
        "selected_ids": [case["case_id"] for case in cases],
        "counts": {"cases": len(cases), "fallback_by_method": fallback_by_method},
        "deterministic_algorithms_requested": deterministic_algorithms,
        "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "gt_in_prediction": False,
        "prediction_saved_before_gt": True,
        "compact_replay_exact_before_gt": True,
        "prediction_inputs": "frozen native geometry, calibrated K, RGB matches, saved BA/candidate cameras",
        "composition_boundary": "BA controls compose saved BA cameras with native/refitted dense depth; BA did not emit dense maps",
        "ba_pose_only_score_convention": "saved BA c2w is emitted unchanged and is never translation-rescaled before score_prediction",
        "precision_convention": "source camera dtype is preserved in compact output; frozen refit objective uses float32 cameras",
        "by_role": by_role,
        "cost": {
            "wall_seconds": time.perf_counter() - started,
            "optimization_seconds_by_method": optimization_seconds,
            "native_model_calls": 0,
            "pair_model_calls": 0,
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device))
            if torch.device(device).type == "cuda" else 0,
        },
        "sources": {
            "native_cache_directory": str(native_dir),
            "matches_directory": str(match_dir),
            "ba_predictions_directory": str(ba_dir),
            "candidate_compact_directory": str(candidate_dir),
        },
        "module_sources": {
            "dense_control_runner": str(Path(__file__).resolve()),
            "dense_controls": str(Path(_controls.__file__).resolve()),
            "scale_transfer_refinement": str(Path(_controls._scale.__file__).resolve()),
        },
        "artifacts": {
            "compact_directory": str(compact_dir.resolve()),
            "per_case_scores": str(per_case_path.resolve()),
        },
    }
    _write_json(output_path / "summary.json", _json_numbers(report))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--backbone", choices=("map", "pi3x"), required=True)
    parser.add_argument("--roles", nargs="+", choices=ROLES, required=True)
    parser.add_argument("--native-cache-dir", required=True)
    parser.add_argument("--matches-dir", required=True)
    parser.add_argument("--ba-predictions-dir", required=True)
    parser.add_argument("--candidate-compact-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(deterministic_algorithms=True)
    parser.add_argument("--nondeterministic", action="store_false", dest="deterministic_algorithms")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    document = json.loads(Path(args.manifest).resolve().read_text(encoding="utf-8"))
    rows = document.get("rows") if isinstance(document, Mapping) else document
    if not isinstance(rows, list):
        raise ValueError("manifest must be a row list or an object containing rows")
    report = run_dense_controls(
        rows, root=args.root, output_dir=args.output_dir, backbone=args.backbone,
        roles=args.roles, native_cache_dir=args.native_cache_dir,
        matches_dir=args.matches_dir, ba_predictions_dir=args.ba_predictions_dir,
        candidate_compact_dir=args.candidate_compact_dir, device=args.device,
        deterministic_algorithms=args.deterministic_algorithms,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "COMPACT_FORMAT", "METHODS", "load_candidate_control", "load_compact_control",
    "persist_controls_then_load_supervision", "replay_compact_control",
    "run_dense_controls", "save_compact_control",
]
