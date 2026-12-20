"""Aggregate the four matched full-DEV dense-control cohorts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np


HERE = Path(__file__).resolve().parent

import aggregate_mechanisms as _metrics


COHORTS = (("map", "nusc"), ("map", "tart"), ("pi3x", "nusc"), ("pi3x", "tart"))
METHODS = (
    "native", "ba_native_depth", "ba_native_refit", "candidate_native_depth",
    "candidate_native_refit", "candidate_warm_transfer",
)
CONTROL_METHODS = METHODS[1:]
METRICS = _metrics.METRICS
CONTRASTS = {
    "warm_vs_native": ("candidate_warm_transfer", "native"),
    "warm_vs_ba_native_depth": ("candidate_warm_transfer", "ba_native_depth"),
    "warm_vs_ba_native_refit": ("candidate_warm_transfer", "ba_native_refit"),
    "candidate_native_refit_vs_ba_native_refit": (
        "candidate_native_refit", "ba_native_refit"
    ),
    "ba_refit_vs_ba_native_depth": ("ba_native_refit", "ba_native_depth"),
    "candidate_refit_vs_candidate_native_depth": (
        "candidate_native_refit", "candidate_native_depth"
    ),
    "warm_vs_candidate_native_refit": (
        "candidate_warm_transfer", "candidate_native_refit"
    ),
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _index(cases: Sequence[Mapping], label: str) -> dict[str, Mapping]:
    result = {}
    for case in cases:
        case_id = str(case["case_id"])
        if case_id in result:
            raise ValueError(f"duplicate case ID {case_id} in {label}")
        result[case_id] = case
    return result


def _load_run(directory: Path, label: str) -> tuple[dict, list[dict], dict[str, dict]]:
    summary = _read(directory / "summary.json")
    if summary.get("status") != "complete":
        raise ValueError(f"incomplete {label} run {directory}")
    cases = _read(directory / "per_case_scores.json").get("cases", [])
    if not cases:
        raise ValueError(f"empty {label} run {directory}")
    indexed = _index(cases, label)
    selected = list(map(str, summary.get("selected_ids", [])))
    if len(selected) != len(set(selected)) or set(selected) != set(indexed):
        raise ValueError(f"{label} summary selected case IDs do not match emitted cases")
    if int(summary.get("selected_rows", -1)) != len(cases):
        raise ValueError(f"{label} summary does not account for every case")
    return summary, cases, indexed


def _require_receipts(summary: Mapping, cases: Sequence[Mapping], label: str) -> None:
    required = {
        "deterministic_algorithms_requested": True,
        "deterministic_algorithms_enabled": True,
        "gt_in_prediction": False,
        "compact_replay_exact_before_gt": True,
    }
    for key, wanted in required.items():
        if summary.get(key) is not wanted:
            raise ValueError(f"invalid {key} receipt in {label}")
    for case in cases:
        case_id = case["case_id"]
        if case.get("prediction_saved_before_gt") is not True:
            raise ValueError(f"invalid prediction-before-GT receipt for {case_id}")
        if case.get("compact_replay_exact_before_gt") is not True:
            raise ValueError(f"invalid replay receipt for {case_id}")


def _validate_camera_receipts(case: Mapping) -> None:
    arms = case.get("arms", {})
    for source, pair in {
        "ba": ("ba_native_depth", "ba_native_refit"),
        "candidate": ("candidate_native_depth", "candidate_native_refit"),
    }.items():
        receipt = case.get("camera_pair_receipts", {}).get(source, {})
        applicable = all(arms.get(method, {}).get("status") == "complete" for method in pair)
        if receipt.get("applicable") is not applicable:
            raise ValueError(f"invalid {source} camera receipt for {case['case_id']}")
        if applicable and not (
            receipt.get("camera_tensor_exact") is True
            and receipt.get("camera_scores_exact") is True
        ):
            raise ValueError(f"non-exact applicable {source} camera receipt for {case['case_id']}")
        if not applicable and not receipt.get("reason"):
            raise ValueError(f"missing non-applicable {source} receipt reason for {case['case_id']}")


def _paired_summary(method: list[dict], reference: list[dict], metric: str) -> dict:
    references = {row["case_id"]: row for row in reference}
    deltas, by_group = [], defaultdict(list)
    over_five = zero_baseline = 0
    for row in method:
        ref = references.get(row["case_id"])
        value = row["metrics"].get(metric)
        baseline = ref["metrics"].get(metric) if ref else None
        if value is None or baseline is None:
            continue
        delta = value - baseline
        deltas.append(delta)
        by_group[row["group_id"]].append(delta)
        if baseline == 0:
            zero_baseline += 1
        elif delta / baseline > 0.05:
            over_five += 1
    valid = len(deltas)
    method_mean = _metrics._equal_group_mean(method, metric)
    reference_mean = _metrics._equal_group_mean(reference, metric)
    result = {
        "sign": "method_minus_reference",
        "lower_is_better": True,
        "requested_pairs": len(method),
        "valid_pairs": valid,
        "missing_pairs": len(method) - valid,
        "relative_worsening_threshold": 0.05,
        "relative_worsening_denominator": "nonzero_reference_valid_pairs",
        "relative_worsening_applicable_pairs": valid - zero_baseline,
        "relative_worsening_non_applicable_zero_baseline_pairs": zero_baseline,
        "relative_worsening_over_5_percent_count": over_five,
        "percent_gain_from_equal_group_means": (
            (reference_mean - method_mean) / reference_mean * 100.0
            if method_mean is not None and reference_mean not in (None, 0) else None
        ),
    }
    if not deltas:
        result.update({
            "group_balanced_mean_delta": None, "median_delta": None,
            "p95_delta": None, "improvement_count": 0, "tie_count": 0,
            "worsening_count": 0,
        })
        return result
    values = np.asarray(deltas, dtype=np.float64)
    result.update({
        "group_balanced_mean_delta": float(np.mean([np.mean(v) for v in by_group.values()])),
        "median_delta": float(np.median(values)),
        "p95_delta": float(np.quantile(values, 0.95)),
        "improvement_count": int(np.sum(values < -1e-12)),
        "tie_count": int(np.sum(np.abs(values) <= 1e-12)),
        "worsening_count": int(np.sum(values > 1e-12)),
    })
    return result


def _fallback(cases: Sequence[Mapping], method: str) -> dict:
    rows = [case for case in cases if case["arms"][method].get("fallback") is True]
    return {
        "count": len(rows),
        "case_ids": [str(case["case_id"]) for case in rows],
        "reasons": dict(Counter(str(case["arms"][method].get("reason")) for case in rows)),
    }


def _receipt_coverage(cases: Sequence[Mapping]) -> dict:
    result = {}
    for source in ("ba", "candidate"):
        receipts = [case["camera_pair_receipts"][source] for case in cases]
        result[source] = {
            "requested_cases": len(cases),
            "applicable_cases": sum(item["applicable"] is True for item in receipts),
            "non_applicable_cases": sum(item["applicable"] is False for item in receipts),
            "camera_tensor_exact_cases": sum(item.get("camera_tensor_exact") is True for item in receipts),
            "camera_scores_exact_cases": sum(item.get("camera_scores_exact") is True for item in receipts),
        }
    return result


def aggregate_cohort(backbone: str, domain: str, runs: Path, scale_runs: Path) -> dict:
    """Validate and aggregate one cohort without labelling a subset complete."""
    dense_dir = Path(runs) / f"full_{backbone}_{domain}_v1"
    scale_dir = Path(scale_runs) / f"full_{backbone}_{domain}_s320_v1"
    dense_summary, dense_cases, dense_index = _load_run(dense_dir, "dense-control")
    scale_summary, scale_cases, scale_index = _load_run(scale_dir, "scale-transfer")
    if dense_summary.get("backbone") != backbone or scale_summary.get("backbone") != backbone:
        raise ValueError(f"backbone mismatch for {backbone}/{domain}")
    if dense_summary.get("roles") != ["DEV"] or scale_summary.get("roles") != ["DEV"]:
        raise ValueError(f"{backbone}/{domain} is not an exact DEV run")
    if dense_summary.get("evaluation_phases") != ["development"]:
        raise ValueError(f"{backbone}/{domain} is not labelled development")
    if set(dense_summary.get("methods", [])) != set(CONTROL_METHODS):
        raise ValueError(f"dense-control methods differ for {backbone}/{domain}")
    if int(scale_summary.get("steps", -1)) != 320:
        raise ValueError(f"scale-transfer source is not the frozen s320 run for {backbone}/{domain}")
    if int(dense_summary.get("counts", {}).get("cases", -1)) != len(dense_cases):
        raise ValueError(f"dense-control counts do not account for every case in {backbone}/{domain}")
    _require_receipts(dense_summary, dense_cases, "dense-control")
    _require_receipts(scale_summary, scale_cases, "scale-transfer")
    if dense_summary.get("prediction_saved_before_gt") is not True:
        raise ValueError("invalid dense-control summary prediction-before-GT receipt")
    if set(dense_index) != set(scale_index):
        raise ValueError("case IDs differ between dense-control and scale-transfer runs")

    source_directory = str(
        dense_summary.get("sources", {}).get("candidate_compact_directory", "")
    ).strip()
    if not source_directory:
        raise ValueError("candidate source identity is empty")
    fallback_counts = {method: 0 for method in CONTROL_METHODS}
    for case_id, dense in dense_index.items():
        scale = scale_index[case_id]
        if dense.get("role") != "DEV" or dense.get("evaluation_phase") != "development":
            raise ValueError(f"case {case_id} lacks explicit DEV/development label")
        if scale.get("role") != "DEV":
            raise ValueError(f"scale-transfer case {case_id} is not DEV")
        if str(dense.get("group_id")) != str(scale.get("group_id")):
            raise ValueError(f"group mismatch for {case_id}")
        if set(dense.get("scores", {})) != set(METHODS) or set(
            dense.get("coherent_metrics", {})
        ) != set(METHODS):
            raise ValueError(f"six-method scores are incomplete for {case_id}")
        if set(dense.get("arms", {})) != set(CONTROL_METHODS):
            raise ValueError(f"control states are incomplete for {case_id}")
        _validate_camera_receipts(dense)
        for method in CONTROL_METHODS:
            fallback_counts[method] += dense["arms"][method].get("fallback") is True
        source = str(dense.get("artifacts", {}).get("candidate_source_compact_npz", "")).strip()
        expected_source = str(
            scale.get("artifacts", {}).get("compact_states", {}).get("centered_transfer", "")
        ).strip()
        if not source or not expected_source:
            raise ValueError(f"candidate source identity is empty for {case_id}")
        if source != expected_source:
            raise ValueError(f"candidate source identity differs for {case_id}")
        if dense["scores"]["native"] != scale["scores"].get("native"):
            raise ValueError(f"native scores differ from scale source for {case_id}")
        if dense["coherent_metrics"]["native"] != scale["coherent_metrics"].get("native"):
            raise ValueError(f"native coherent metrics differ from scale source for {case_id}")
        if dense["scores"]["candidate_warm_transfer"] != scale["scores"].get(
            "centered_transfer"
        ):
            raise ValueError(f"candidate warm scores differ from scale source for {case_id}")
        if dense["coherent_metrics"]["candidate_warm_transfer"] != scale[
            "coherent_metrics"
        ].get("centered_transfer"):
            raise ValueError(f"candidate warm coherent metrics differ from scale source for {case_id}")
    reported_fallbacks = dense_summary.get("counts", {}).get("fallback_by_method", {})
    if any(int(reported_fallbacks.get(method, -1)) != count for method, count in fallback_counts.items()):
        raise ValueError(f"fallback counts disagree with cases for {backbone}/{domain}")

    case_ids = [str(case["case_id"]) for case in dense_cases]
    records = {
        method: [
            _metrics._record(
                case_id, str(dense_index[case_id]["group_id"]),
                {metric: _metrics._metric(dense_index[case_id], method, metric) for metric in METRICS},
            )
            for case_id in case_ids
        ]
        for method in METHODS
    }
    absolute = {
        method: {metric: _metrics._equal_group_mean(rows, metric) for metric in METRICS}
        for method, rows in records.items()
    }
    contrasts = {
        name: {
            metric: _paired_summary(records[method], records[reference], metric)
            for metric in METRICS
        }
        for name, (method, reference) in CONTRASTS.items()
    }
    return {
        "backbone": backbone, "domain": domain, "role": "DEV",
        "windows": len(case_ids),
        "groups": len({case["group_id"] for case in dense_cases}),
        "case_ids": case_ids,
        "group_ids": sorted({str(case["group_id"]) for case in dense_cases}),
        "absolute_equal_group_means": absolute,
        "contrasts": contrasts,
        "raw_counts": {
            method: {
                metric: sum(row["metrics"].get(metric) is not None for row in rows)
                for metric in METRICS
            }
            for method, rows in records.items()
        },
        "fallback": {method: _fallback(dense_cases, method) for method in CONTROL_METHODS},
        "camera_pair_receipt_coverage": _receipt_coverage(dense_cases),
        "source_identity": {
            "candidate_compact_directory": source_directory,
            "kind": "nonempty_paths_matched_per_case",
        },
        "source_parity": {
            "native_vs_scale_native": {
                "scores_exact": True, "coherent_metrics_exact": True,
            },
            "candidate_warm_transfer_vs_scale_centered_transfer": {
                "scores_exact": True, "coherent_metrics_exact": True,
            },
        },
        "sources": {
            "dense_control": str(dense_dir.resolve()),
            "scale_transfer": str(scale_dir.resolve()),
        },
    }


def aggregate_experiment(runs: Path, scale_runs: Path) -> dict:
    cohorts = {
        f"{domain}_{backbone}_dev": aggregate_cohort(backbone, domain, runs, scale_runs)
        for backbone, domain in COHORTS
    }
    return {
        "schema": "geometryten.revision_r2.dense_controls.full.aggregate.v1",
        "status": "complete", "role": "DEV", "development_only": True,
        "cohorts": cohorts,
        "aggregation": {
            "absolute": "mean of per-group means; groups weighted equally",
            "paired": "per-window method minus reference; lower is better",
            "percent_gain": "ratio of equal-group means, never a mean of per-window percentages",
            "relative_worsening": ">5% among valid pairs with nonzero reference only",
            "main_comparison": "candidate_warm_transfer",
            "ba_precision_boundary": (
                "BA rows are composed dense-control scores under the runner camera-precision "
                "convention; they are not substituted from the original BA camera-only table"
            ),
            "selection_boundary": "all four exact frozen DEV cohorts",
        },
    }


def _fmt(value) -> str:
    return "NA" if value is None else f"{value:.6g}"


def render_markdown(document: Mapping) -> str:
    lines = [
        "# Matched dense-control aggregate", "",
        "Development (DEV) evidence only; this is not independent validation. The fixed main "
        "comparison is `candidate_warm_transfer` in every cohort and metric.", "",
        "## Six-method cohort means", "",
        "All entries are means of per-group means (equal group weight). BA entries are composed "
        "dense-control scores, not values copied from the original BA camera-only table.", "",
        "| Cohort | Method | Point rel. | Shared T | R deg | Aligned T | Raw T | Depth raw | Depth aligned |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = (
        "shared_scale_point_relative_error", "shared_scale_translation_m",
        "pose_rotation_deg", "pose_scale_aligned_translation_m",
        "pose_raw_translation_m", "depth_raw_abs_rel", "depth_scale_aligned_abs_rel",
    )
    for name, cohort in document["cohorts"].items():
        for method in METHODS:
            values = cohort["absolute_equal_group_means"][method]
            lines.append(
                f"| {name} | {method} | " + " | ".join(_fmt(values[key]) for key in order) + " |"
            )
    lines += [
        "", "## Key contrasts", "",
        "Deltas are method minus reference. Counts use all valid windows; relative worsening uses "
        "only nonzero-reference valid pairs.", "",
        "| Cohort | Contrast | Point delta | Point gain % | Shared-T delta | Shared-T gain % | >5% point worsening (n/N) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, cohort in document["cohorts"].items():
        for contrast in CONTRASTS:
            point = cohort["contrasts"][contrast]["shared_scale_point_relative_error"]
            trans = cohort["contrasts"][contrast]["shared_scale_translation_m"]
            lines.append(
                f"| {name} | {contrast} | {_fmt(point['group_balanced_mean_delta'])} | "
                f"{_fmt(point['percent_gain_from_equal_group_means'])} | "
                f"{_fmt(trans['group_balanced_mean_delta'])} | "
                f"{_fmt(trans['percent_gain_from_equal_group_means'])} | "
                f"{point['relative_worsening_over_5_percent_count']}/"
                f"{point['relative_worsening_applicable_pairs']} |"
            )
    lines += ["", "## Fallbacks and receipts", ""]
    for name, cohort in document["cohorts"].items():
        fallback = ", ".join(
            f"{method}={cohort['fallback'][method]['count']}" for method in CONTROL_METHODS
        )
        ba = cohort["camera_pair_receipt_coverage"]["ba"]
        candidate = cohort["camera_pair_receipt_coverage"]["candidate"]
        lines.append(
            f"- `{name}`: {cohort['windows']} DEV windows/{cohort['groups']} groups; fallbacks "
            f"{fallback}; applicable exact camera receipts BA {ba['applicable_cases']}/"
            f"{ba['requested_cases']}, candidate {candidate['applicable_cases']}/"
            f"{candidate['requested_cases']}; native and warm source parity exact."
        )
    lines += [
        "", "Zero reference values remain in absolute and paired delta statistics; only their "
        "relative-worsening fraction is non-applicable.", "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--scale-runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    document = aggregate_experiment(args.runs, args.scale_runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    args.report.write_text(render_markdown(document), encoding="utf-8")
    print(json.dumps({"status": "complete", "cohorts": len(document["cohorts"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
