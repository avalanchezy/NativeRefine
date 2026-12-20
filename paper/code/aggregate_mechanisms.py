"""Aggregate matched R2 mechanism screens against frozen R1 DEV controls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np


ARMS = ("joint", "pose_only", "ray_relaxed", "radial_joint")
BUDGETS = (80, 320)
COHORTS = (("map", "nusc"), ("map", "tart"), ("pi3x", "nusc"), ("pi3x", "tart"))
SPLIT_ARM = "depth_strong_pose_weak"
METRICS = (
    "depth_raw_abs_rel",
    "depth_scale_aligned_abs_rel",
    "pose_rotation_deg",
    "pose_raw_translation_m",
    "pose_scale_aligned_translation_m",
    "shared_scale_translation_m",
    "shared_scale_point_relative_error",
)
CAMERA_METRICS = (
    "pose_rotation_deg",
    "pose_raw_translation_m",
    "pose_scale_aligned_translation_m",
)
SCORE_METRICS = {
    "depth_raw_abs_rel": ("raw", "depth_raw_abs_rel"),
    "depth_scale_aligned_abs_rel": ("one_window_aligned", "depth_scale_aligned_abs_rel"),
    "pose_rotation_deg": ("raw", "pose_rotation_deg"),
    "pose_raw_translation_m": ("raw", "pose_raw_translation_m"),
    "pose_scale_aligned_translation_m": (
        "one_window_aligned", "pose_scale_aligned_translation_m"
    ),
}
COHERENT_METRICS = {
    "shared_scale_translation_m",
    "shared_scale_point_relative_error",
}


def _number(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _metric(row: Mapping, arm: str, metric: str):
    """Use the same score/coherent-metric split as the frozen R1 bounds aggregator."""
    if metric in SCORE_METRICS:
        section, key = SCORE_METRICS[metric]
        return _number(row.get("scores", {}).get(arm, {}).get(section, {}).get(key))
    if metric in COHERENT_METRICS:
        return _number(row.get("coherent_metrics", {}).get(arm, {}).get(metric))
    raise KeyError(metric)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _index_unique(rows, id_key: str, *, label: str) -> dict[str, dict]:
    indexed = {}
    for row in rows:
        case_id = str(row[id_key])
        if case_id in indexed:
            raise ValueError(f"duplicate case_id {case_id} in {label}")
        indexed[case_id] = row
    return indexed


def _load_screen(directory: Path, expected_steps: int) -> tuple[dict, list[dict], dict[str, dict]]:
    summary = _read_json(directory / "summary.json")
    if summary.get("status") != "complete":
        raise ValueError(f"incomplete screen run {directory}")
    if int(summary.get("steps", -1)) != expected_steps:
        raise ValueError(
            f"screen steps mismatch in {directory}: expected {expected_steps}, got {summary.get('steps')}"
        )
    cases = _read_json(directory / "per_case_scores.json").get("cases", [])
    if not cases:
        raise ValueError(f"empty screen run {directory}")
    for row in cases:
        if row.get("role") != "DEV":
            raise ValueError(f"screen case {row.get('case_id')} is not DEV in {directory}")
    indexed = _index_unique(cases, "case_id", label=str(directory))
    selected_ids = summary.get("selected_ids")
    if selected_ids is not None:
        if len(selected_ids) != len(set(selected_ids)):
            raise ValueError(f"duplicate case_id in selected_ids for {directory}")
        if set(map(str, selected_ids)) != set(indexed):
            raise ValueError(f"summary selected_ids do not match emitted cases in {directory}")
    selected_rows = summary.get("selected_rows")
    if selected_rows is not None and int(selected_rows) != len(cases):
        raise ValueError(f"summary selected_rows does not match emitted cases in {directory}")
    return summary, cases, indexed


def _load_r1_cases(directory: Path, *, label: str) -> tuple[dict, dict[str, dict]]:
    summary = _read_json(directory / "summary.json")
    if summary.get("status") != "complete":
        raise ValueError(f"incomplete {label} run {directory}")
    rows = [
        row for row in _read_json(directory / "per_case_scores.json").get("cases", [])
        if row.get("role") == "DEV"
    ]
    return summary, _index_unique(rows, "case_id", label=label)


def _load_ba(path: Path) -> tuple[dict, dict[str, dict]]:
    report = _read_json(path)
    if report.get("status") != "complete":
        raise ValueError(f"incomplete proper BA report {path}")
    rows = [row for row in report.get("rows", []) if row.get("role") == "DEV"]
    return report, _index_unique(rows, "id", label="proper BA")


def _record(case_id: str, group_id: str, metrics: Mapping[str, float | None], **extra) -> dict:
    return {
        "case_id": case_id,
        "group_id": str(group_id),
        "metrics": dict(metrics),
        **extra,
    }


def _arm_record(row: Mapping, arm: str) -> dict:
    return _record(
        str(row["case_id"]),
        str(row["group_id"]),
        {metric: _metric(row, arm, metric) for metric in METRICS},
        state=row.get("arms", {}).get(arm, {}),
    )


def _ba_record(case_id: str, group_id: str, row: Mapping | None) -> dict:
    valid = row is not None and row.get("status") == "complete" and isinstance(row.get("scores"), dict)
    scores = row.get("scores", {}) if valid else {}
    return _record(
        case_id,
        group_id,
        {metric: _number(scores.get(metric)) for metric in CAMERA_METRICS},
        state={
            "status": row.get("status") if row is not None else "missing",
            "reason": row.get("reason") if row is not None else "record absent",
        },
    )


def _equal_group_mean(records: list[dict], metric: str):
    by_group = defaultdict(list)
    for record in records:
        value = record["metrics"].get(metric)
        if value is not None:
            by_group[record["group_id"]].append(value)
    if not by_group:
        return None
    return float(np.mean([np.mean(values) for values in by_group.values()]))


def _paired_summary(method: list[dict], reference: list[dict], metric: str) -> dict:
    method_by_id = {record["case_id"]: record for record in method}
    reference_by_id = {record["case_id"]: record for record in reference}
    requested_ids = [record["case_id"] for record in method]
    deltas = []
    relative_gains = []
    relative_by_window = []
    by_group = defaultdict(list)
    by_group_wins = defaultdict(list)
    zero_baseline = 0
    for case_id in requested_ids:
        method_record = method_by_id[case_id]
        reference_record = reference_by_id.get(case_id)
        method_value = method_record["metrics"].get(metric)
        reference_value = reference_record["metrics"].get(metric) if reference_record else None
        if method_value is None or reference_value is None:
            relative_by_window.append(None)
            continue
        delta = method_value - reference_value
        deltas.append(delta)
        group_id = method_record["group_id"]
        by_group[group_id].append(delta)
        by_group_wins[group_id].append(delta < -1e-12)
        if reference_value == 0:
            relative_by_window.append(None)
            zero_baseline += 1
        else:
            gain = (reference_value - method_value) / reference_value
            relative_by_window.append(float(gain))
            relative_gains.append(gain)
    result = {
        "sign": "method_minus_reference",
        "lower_is_better": True,
        "requested_pairs": len(requested_ids),
        "valid_pairs": len(deltas),
        "missing_pairs": len(requested_ids) - len(deltas),
        "groups_with_valid_pairs": len(by_group),
        "relative_gain_defined_pairs": len(relative_gains),
        "relative_gain_undefined_zero_baseline_pairs": zero_baseline,
        "per_window_relative_gain": relative_by_window,
        "mean_relative_gain": float(np.mean(relative_gains)) if relative_gains else None,
    }
    if not deltas:
        return result
    values = np.asarray(deltas, dtype=np.float64)
    result.update({
        "mean_delta": float(values.mean()),
        "median_delta": float(np.median(values)),
        "p95_delta": float(np.quantile(values, 0.95)),
        "worst_delta": float(values.max()),
        "improved_fraction": float(np.mean(values < -1e-12)),
        "worsened_fraction": float(np.mean(values > 1e-12)),
        "tie_fraction": float(np.mean(np.abs(values) <= 1e-12)),
        "group_balanced_mean_delta": float(np.mean([np.mean(v) for v in by_group.values()])),
        "group_balanced_improved_fraction": float(
            np.mean([np.mean(v) for v in by_group_wins.values()])
        ),
    })
    return result


def _raw_counts(records: list[dict], metrics: tuple[str, ...]) -> dict:
    metric_counts = {
        metric: sum(record["metrics"].get(metric) is not None for record in records)
        for metric in metrics
    }
    return {
        "requested_cases": len(records),
        "valid_cases": sum(
            all(record["metrics"].get(metric) is not None for metric in metrics)
            for record in records
        ),
        "metric_valid_counts": metric_counts,
        "metric_missing_counts": {
            metric: len(records) - count for metric, count in metric_counts.items()
        },
    }


def _fallback_summary(records: list[dict]) -> dict:
    statuses = Counter(str(record.get("state", {}).get("status") or "unspecified") for record in records)
    reasons = Counter(
        str(record.get("state", {}).get("reason") or "unspecified")
        for record in records
        if record.get("state", {}).get("status") == "fallback"
    )
    return {
        "requested_cases": len(records),
        "status_counts": dict(sorted(statuses.items())),
        "fallback_count": statuses.get("fallback", 0),
        "fallback_reasons": dict(sorted(reasons.items())),
    }


def _residual_summary(records: list[dict]) -> dict:
    emitted = []
    latent = []
    deltas = []
    by_group = defaultdict(list)
    for record in records:
        state = record.get("state", {})
        emitted_value = _number(state.get("emitted_reprojection_after_pixels"))
        latent_value = _number(state.get("latent_reprojection_after_pixels"))
        if emitted_value is None or latent_value is None:
            continue
        emitted.append(emitted_value)
        latent.append(latent_value)
        delta = emitted_value - latent_value
        deltas.append(delta)
        by_group[record["group_id"]].append(delta)
    result = {
        "requested_cases": len(records),
        "valid_pairs": len(deltas),
        "missing_pairs": len(records) - len(deltas),
        "all_cases_valid": len(deltas) == len(records),
    }
    if deltas:
        result.update({
            "mean_emitted_pixels": float(np.mean(emitted)),
            "mean_latent_pixels": float(np.mean(latent)),
            "mean_emitted_minus_latent": float(np.mean(deltas)),
            "p95_emitted_minus_latent": float(np.quantile(deltas, 0.95)),
            "group_balanced_mean_emitted_minus_latent": float(
                np.mean([np.mean(values) for values in by_group.values()])
            ),
        })
    return result


def _parity(method: list[dict], reference: list[dict]) -> dict:
    reference_by_id = {record["case_id"]: record for record in reference}
    maximum = {}
    tolerances = {}
    for metric in METRICS:
        differences = [
            abs(record["metrics"][metric] - reference_by_id[record["case_id"]]["metrics"][metric])
            for record in method
            if record["metrics"].get(metric) is not None
            and reference_by_id[record["case_id"]]["metrics"].get(metric) is not None
        ]
        maximum[metric] = float(max(differences)) if differences else None
        tolerances[metric] = 1e-7 if metric in CAMERA_METRICS else 0.0
    valid = [value for value in maximum.values() if value is not None]
    exact = len(valid) == len(METRICS) and all(value == 0 for value in valid)
    within = len(valid) == len(METRICS) and all(
        maximum[metric] <= tolerances[metric] for metric in METRICS
    )
    return {
        "status": "exact" if exact else "within_tolerance" if within else "mismatch",
        "exact": exact,
        "within_tolerance": within,
        "max_abs_difference": float(max(valid)) if valid else None,
        "max_abs_difference_by_metric": maximum,
        "absolute_tolerance_by_metric": tolerances,
    }


def _validate_group(case_id: str, expected: str, row: Mapping, key: str, label: str) -> None:
    actual = str(row[key])
    if actual != expected:
        raise ValueError(f"group mismatch for {case_id} in {label}: {actual} != {expected}")


def _aggregate_cohort(
    backbone: str,
    domain: str,
    screens: dict[int, tuple[dict, list[dict], dict[str, dict]]],
    bounded: dict[str, dict],
    split: dict[str, dict],
    ba: dict[str, dict],
) -> dict:
    _, rows80, index80 = screens[80]
    _, _, index320 = screens[320]
    if set(index80) != set(index320):
        raise ValueError(f"case IDs differ between budgets for {backbone}/{domain}")
    case_ids = [str(row["case_id"]) for row in rows80]
    groups = {case_id: str(index80[case_id]["group_id"]) for case_id in case_ids}
    for case_id in case_ids:
        _validate_group(case_id, groups[case_id], index320[case_id], "group_id", "screen s320")
        if index80[case_id].get("scores", {}).get("native") != index320[case_id].get("scores", {}).get("native"):
            raise ValueError(f"native scores differ between budgets for {case_id}")
        if index80[case_id].get("coherent_metrics", {}).get("native") != index320[case_id].get("coherent_metrics", {}).get("native"):
            raise ValueError(f"native coherent metrics differ between budgets for {case_id}")
        if case_id not in bounded:
            raise ValueError(f"screened case {case_id} missing from R1 bounded")
        if case_id not in split:
            raise ValueError(f"screened case {case_id} missing from R1 split")
        _validate_group(case_id, groups[case_id], bounded[case_id], "group_id", "R1 bounded")
        _validate_group(case_id, groups[case_id], split[case_id], "group_id", "R1 split")
        if case_id in ba:
            _validate_group(case_id, groups[case_id], ba[case_id], "group", "proper BA")

    records: dict[str, list[dict]] = {
        "native": [_arm_record(index80[case_id], "native") for case_id in case_ids],
        "r1_bounded": [_arm_record(bounded[case_id], "bounded") for case_id in case_ids],
        "r1_split80": [_arm_record(split[case_id], SPLIT_ARM) for case_id in case_ids],
        "proper_ba": [_ba_record(case_id, groups[case_id], ba.get(case_id)) for case_id in case_ids],
    }
    for steps in BUDGETS:
        index = screens[steps][2]
        for arm in ARMS:
            records[f"{arm}_s{steps}"] = [_arm_record(index[case_id], arm) for case_id in case_ids]

    method_metrics = {
        name: CAMERA_METRICS if name == "proper_ba" else METRICS for name in records
    }
    absolute = {
        name: {metric: _equal_group_mean(values, metric) for metric in method_metrics[name]}
        for name, values in records.items()
    }
    paired_vs_native = {
        name: {
            metric: _paired_summary(values, records["native"], metric)
            for metric in method_metrics[name]
        }
        for name, values in records.items()
    }
    paired_vs_split = {
        name: {
            metric: _paired_summary(values, records["r1_split80"], metric)
            for metric in method_metrics[name]
        }
        for name, values in records.items()
    }
    paired_vs_ba = {
        name: {
            metric: _paired_summary(values, records["proper_ba"], metric)
            for metric in CAMERA_METRICS
        }
        for name, values in records.items()
    }
    attribution = {}
    for steps in BUDGETS:
        contrasts = (
            ("ray_relaxed_minus_joint", "ray_relaxed", "joint"),
            ("radial_joint_minus_joint", "radial_joint", "joint"),
            ("joint_minus_pose_only", "joint", "pose_only"),
        )
        for label, method, reference in contrasts:
            attribution[f"{label}_s{steps}"] = {
                metric: _paired_summary(
                    records[f"{method}_s{steps}"], records[f"{reference}_s{steps}"], metric
                )
                for metric in METRICS
            }

    ba_failed = []
    ba_missing = []
    for case_id in case_ids:
        row = ba.get(case_id)
        if row is None:
            ba_missing.append(case_id)
        elif row.get("status") != "complete" or not isinstance(row.get("scores"), dict):
            ba_failed.append({
                "case_id": case_id,
                "status": row.get("status"),
                "reason": row.get("reason"),
            })
    proper_ba_coverage = {
        "requested_cases": len(case_ids),
        "complete_cases": len(case_ids) - len(ba_failed) - len(ba_missing),
        "failed_cases": len(ba_failed),
        "missing_cases": len(ba_missing),
        "failed": ba_failed,
        "missing_ids": ba_missing,
    }
    r2_names = [f"{arm}_s{steps}" for steps in BUDGETS for arm in ARMS]
    fallback_names = ["r1_bounded", "r1_split80", *r2_names]
    return {
        "backbone": backbone,
        "domain": domain,
        "role": "DEV",
        "windows": len(case_ids),
        "groups": len(set(groups.values())),
        "case_ids": case_ids,
        "group_ids": sorted(set(groups.values())),
        "absolute_equal_group_means": absolute,
        "paired_vs_native": paired_vs_native,
        "paired_vs_split80": paired_vs_split,
        "paired_vs_proper_ba": paired_vs_ba,
        "attribution_contrasts": attribution,
        "raw_counts": {
            name: _raw_counts(values, method_metrics[name]) for name, values in records.items()
        },
        "fallback": {name: _fallback_summary(records[name]) for name in fallback_names},
        "emitted_vs_latent_residuals": {
            name: _residual_summary(records[name]) for name in r2_names
        },
        "proper_ba_coverage": proper_ba_coverage,
        "joint80_r1_split80_parity": _parity(records["joint_s80"], records["r1_split80"]),
        "native_control_consistency": {
            "r2_s80_vs_r1_bounded_native": _parity(
                records["native"], [_arm_record(bounded[case_id], "native") for case_id in case_ids]
            ),
            "r2_s80_vs_r1_split_native": _parity(
                records["native"], [_arm_record(split[case_id], "native") for case_id in case_ids]
            ),
        },
    }


def aggregate_experiment(r2_runs: Path, revision1: Path) -> dict:
    """Load and aggregate all four matched DEV cohorts at 80 and 320 steps."""
    r2_runs = Path(r2_runs)
    revision1 = Path(revision1)
    cohorts = {}
    sources = {}
    for backbone, domain in COHORTS:
        screens = {}
        screen_sources = {}
        for steps in BUDGETS:
            path = r2_runs / f"screen_{backbone}_{domain}_s{steps}_v1"
            screens[steps] = _load_screen(path, steps)
            screen_sources[f"s{steps}"] = str(path.resolve())
        bounds_path = revision1 / "runs" / f"bounds_{backbone}_{domain}_v1"
        split_path = (
            revision1 / "exploratory_prior_split" / "runs"
            / f"prior_split_{backbone}_{domain}_dev_v1"
        )
        ba_path = revision1 / "runs" / f"ba_prior_{backbone}_{domain}_v1" / "report.json"
        _, bounded = _load_r1_cases(bounds_path, label="R1 bounded")
        _, split = _load_r1_cases(split_path, label="R1 split")
        _, ba = _load_ba(ba_path)
        name = f"{domain}_{backbone}_dev"
        cohorts[name] = _aggregate_cohort(backbone, domain, screens, bounded, split, ba)
        sources[name] = {
            "screens": screen_sources,
            "r1_bounded": str(bounds_path.resolve()),
            "r1_split80": str(split_path.resolve()),
            "proper_ba": str(ba_path.resolve()),
        }
    return {
        "schema": "geometryten.revision_r2.mechanism.aggregate.v1",
        "status": "complete",
        "exploratory_development_only": True,
        "cohorts": cohorts,
        "sources": sources,
        "aggregation": {
            "selection_boundary": "DEV screen only; identical screened IDs across matched controls",
            "absolute": "mean of per-group means; groups weighted equally",
            "paired": "method minus reference; every metric is lower-is-better",
            "proper_ba_boundary": "proper BA has only the three camera metrics; dense scores are not imputed",
            "relative_gain": "(reference - method) / reference; null for a zero reference",
            "oracle_selection": False,
        },
    }


def _fmt(value) -> str:
    return "N/A" if value is None else f"{value:.6g}"


def render_markdown(report: Mapping) -> str:
    lines = [
        "# Exploratory DEV mechanism screen",
        "",
        "This is a matched-case development diagnostic, not manuscript evidence.",
        "",
        "All deltas are method minus reference; negative values improve lower-is-better errors.",
    ]
    for name, cohort in report["cohorts"].items():
        parity = cohort["joint80_r1_split80_parity"]
        ba = cohort["proper_ba_coverage"]
        lines.extend([
            "",
            f"## {name}",
            "",
            f"{cohort['windows']} windows, {cohort['groups']} equal-weight groups; "
            f"joint80/split80 parity: {parity['status']} (max |difference| "
            f"{_fmt(parity['max_abs_difference'])}); proper BA complete/failed/missing: "
            f"{ba['complete_cases']}/{ba['failed_cases']}/{ba['missing_cases']}.",
            "",
            "| Arm | Steps | rotation vs native | SA translation vs native | shared translation vs native | fallbacks |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for steps in BUDGETS:
            for arm in ARMS:
                method = f"{arm}_s{steps}"
                paired = cohort["paired_vs_native"][method]
                lines.append(
                    f"| {arm} | {steps} | "
                    f"{_fmt(paired['pose_rotation_deg'].get('group_balanced_mean_delta'))} | "
                    f"{_fmt(paired['pose_scale_aligned_translation_m'].get('group_balanced_mean_delta'))} | "
                    f"{_fmt(paired['shared_scale_translation_m'].get('group_balanced_mean_delta'))} | "
                    f"{cohort['fallback'][method]['fallback_count']} |"
                )
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--revision1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    document = aggregate_experiment(args.runs, args.revision1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.report.write_text(render_markdown(document), encoding="utf-8")
    print(json.dumps({"status": document["status"], "cohorts": len(document["cohorts"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
