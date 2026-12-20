"""Aggregate the complete locked ten-job final roster without mixing DEV or partial attempts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_dense_controls as dense

metric_helpers = dense._metrics
METHODS = ("native", "centered_joint", "candidate_warm_transfer", "ba_native_depth",
           "ba_native_refit", "candidate_native_depth", "candidate_native_refit")
METRICS = (*dense.METRICS, "pose_rotation_so3_projected_deg")
OLD_COUNTS = {"nusc_cal": (15, 4), "tart_cal": (64, 2), "tum_observed": (155, 3)}
FRESH = ("nostructure_texture_far", "teddy")
COHORTS = (*OLD_COUNTS, *FRESH)
ROSTER = tuple(f"{backbone}_{cohort}" for backbone in ("map", "pi3x") for cohort in COHORTS)
CONTRASTS = {"warm_vs_native": "native", "warm_vs_ba_native_refit": "ba_native_refit",
             "warm_vs_candidate_native_refit": "candidate_native_refit", "warm_vs_centered_joint": "centered_joint"}


def _load_final(directory, backbone, cohort):
    fresh = cohort in FRESH
    required = ("summary.json", "per_case_scores.json", "manifest.json", "FINAL_METHOD_LOCK.json")
    if fresh:
        required += ("staging_receipt.json", "source_manifest.json")
    for filename in required:
        if not (directory / filename).is_file():
            raise FileNotFoundError(f"pending final job {directory}: missing {filename}")
    summary, cases, indexed = dense._load_run(directory, "final")
    manifest = dense._read(directory / "manifest.json")
    rows = metric_helpers._index_unique(manifest["rows"], "id", label="final manifest")
    lock = dense._read(directory / "FINAL_METHOD_LOCK.json")
    role = "CAL" if cohort.endswith("_cal") else "TEST_NEW"
    phase = "fresh_frozen" if fresh else "previously_observed"
    if (lock.get("method"), lock.get("stage1_steps"), lock.get("refit_steps"), lock.get("seed")) != ("centered_transfer", 320, 80, 42):
        raise ValueError("final method lock differs from the declared 320+80/seed42 method")
    if summary.get("method_lock") != lock or set(lock.get("comparators", [])) != set(METHODS):
        raise ValueError("summary and saved method lock disagree")
    if lock.get("old_cohorts_previously_observed") is not True:
        raise ValueError("old exposure must be explicitly acknowledged")
    if set(lock.get("sequences", [])) != {f"rgbd_dataset_freiburg3_{name}" for name in FRESH}:
        raise ValueError("fresh recording roster differs from protocol")
    if summary.get("backbone") != backbone or summary.get("roles") != [role] or summary.get("evaluation_phases") != [phase]:
        raise ValueError(f"backbone/role/phase mismatch in {directory}")
    if set(summary.get("methods", [])) != set(METHODS) or set(rows) != set(indexed):
        raise ValueError("seven-method or full manifest membership mismatch")
    groups = {str(case["group_id"]) for case in cases}
    if fresh:
        if groups != {f"rgbd_dataset_freiburg3_{cohort}"}:
            raise ValueError("fresh rows do not belong to the locked recording")
        staging = dense._read(directory / "staging_receipt.json")
        source = dense._read(directory / "source_manifest.json")
        sequence = f"rgbd_dataset_freiburg3_{cohort}"
        expected = {f"{sequence}_f{start:06d}": [start, start + 10, start + 20]
                    for start in range(0, len(source["frames"]) - 20, 30)}
        if staging.get("status") != "complete" or source.get("status") != "complete" or source.get("sequence") != sequence:
            raise ValueError("fresh staged source is not the complete declared recording")
        if staging.get("cases_written") != len(cases) or set(expected) != set(rows) or any(
                rows[case_id].get("source_frame_indices") != frames for case_id, frames in expected.items()):
            raise ValueError("final fresh membership differs from the complete staged window schedule")
    elif (len(cases), len(groups)) != OLD_COUNTS[cohort]:
        raise ValueError(f"old cohort {cohort} requires exact window/group counts {OLD_COUNTS[cohort]}")
    if summary.get("counts", {}).get("cases") != len(cases) or summary.get("prediction_saved_before_gt") is not True:
        raise ValueError("incomplete final summary accounting or prediction receipt")
    dense._require_receipts(summary, cases, str(directory))
    preparation = summary.get("preparation", {})
    if preparation.get("gt_in_prediction") is not False or preparation.get("compact_replay_exact_before_gt") is not True:
        raise ValueError("invalid source preparation prediction/replay barrier")
    source_rows = dense._index(preparation.get("case_receipts", []), "source preparation")
    if set(source_rows) != set(indexed) or set(preparation.get("selected_ids", [])) != set(indexed):
        raise ValueError("source preparation does not account for every manifest ID")
    calls = len(cases) if fresh else 0
    if preparation.get("native_model_calls") != calls or summary.get("cost", {}).get("native_model_calls") != calls:
        raise ValueError("native model calls do not match fresh/live or old/cache protocol")
    for case in cases:
        case_id = case["case_id"]
        row, receipt = rows[case_id], source_rows[case_id]
        if case.get("input_id") != case_id or str(row.get("group")) != str(case["group_id"]):
            raise ValueError(f"manifest input/group membership mismatch: {case_id}")
        for source in (case, row, receipt):
            if source.get("role") != role or source.get("evaluation_phase") != phase:
                raise ValueError(f"invalid role/phase for {case_id}")
        if receipt.get("native_replay_exact") is not True or receipt.get("compact_replay_exact") is not True:
            raise ValueError(f"preparation replay failed for {case_id}")
        if any(set(case.get(key, {})) != set(METHODS) for key in ("scores", "coherent_metrics", "rotation_precision_diagnostic")):
            raise ValueError(f"seven-method metric support incomplete for {case_id}")
        if set(case.get("arms", {})) != set(METHODS) - {"native"}:
            raise ValueError(f"six non-native arm states incomplete for {case_id}")
        dense._validate_camera_receipts(case)
        coverage = case["scores"]["native"]["raw"].get("coverage", {})
        if not coverage or case.get("common_support", {}).get("all_arms_same_depth_support") is not True:
            raise ValueError(f"missing common support for {case_id}")
        if coverage.get("depth_scored", 0) <= 0 or coverage.get("depth_scored") != coverage.get("depth_gt_valid") or coverage.get("pose_scored") != coverage.get("pose_requested"):
            raise ValueError(f"incomplete finite GT support for {case_id}")
        for method in METHODS:
            if case["scores"][method]["raw"].get("coverage") != coverage:
                raise ValueError(f"unequal seven-arm scoring support for {case_id}")
            values = {metric: metric_helpers._metric(case, method, metric) for metric in dense.METRICS}
            rotation = case["rotation_precision_diagnostic"][method]
            if rotation.get("pair_count") != coverage["pose_requested"] or len(rotation.get("pair_degrees", [])) != coverage["pose_requested"] or any(
                    metric_helpers._number(value) is None for value in rotation.get("pair_degrees", [])):
                raise ValueError(f"SO(3) pair support is incomplete for {case_id}/{method}")
            values["pose_rotation_so3_projected_deg"] = metric_helpers._number(rotation.get("mean_deg"))
            if any(value is None for value in values.values()):
                raise ValueError(f"nonfinite or missing metric for {case_id}/{method}")
            if method != "native":
                arm = case["arms"][method]
                if arm.get("status") not in ("complete", "fallback") or arm.get("fallback") is not (arm["status"] == "fallback"):
                    raise ValueError(f"invalid explicit fallback state for {case_id}/{method}")
        case["preparation_timing_seconds"] = receipt["timing_seconds"]
    for method in METHODS[1:]:
        if summary["counts"]["fallback_by_method"].get(method) != dense._fallback(cases, method)["count"]:
            raise ValueError(f"fallback accounting mismatch for {method}")
    return summary, cases, lock


def _statistics(cases):
    records = {}
    for method in METHODS:
        records[method] = []
        for case in cases:
            values = {metric: metric_helpers._metric(case, method, metric) for metric in dense.METRICS}
            values["pose_rotation_so3_projected_deg"] = float(case["rotation_precision_diagnostic"][method]["mean_deg"])
            records[method].append(metric_helpers._record(case["case_id"], case["group_id"], values))
    contrasts = {}
    for name, reference in CONTRASTS.items():
        contrasts[name] = {}
        for metric in METRICS:
            paired = dense._paired_summary(records["candidate_warm_transfer"], records[reference], metric)
            paired["mean_delta"] = float(np.mean([a["metrics"][metric] - b["metrics"][metric]
                for a, b in zip(records["candidate_warm_transfer"], records[reference])]))
            contrasts[name][metric] = paired
    return {"windows": len(cases), "case_ids": [case["case_id"] for case in cases],
            "absolute_equal_group_means": {method: {metric: metric_helpers._equal_group_mean(values, metric)
                for metric in METRICS} for method, values in records.items()},
            "contrasts": contrasts, "fallback": {method: dense._fallback(cases, method) for method in METHODS[1:]}}


def _cohort(backbone, cohort, selected_runs):
    cases = [case for _, _, rows in selected_runs for case in rows]
    dense._index(cases, "combined final cohort")
    result = _statistics(cases)
    groups = sorted({str(case["group_id"]) for case in cases})
    fresh = cases[0]["evaluation_phase"] == "fresh_frozen"
    result.update(backbone=backbone, cohort=cohort, role=cases[0]["role"], evaluation_phase=cases[0]["evaluation_phase"],
                  groups=len(groups), group_ids=groups, sources=[str(path.resolve()) for path, _, _ in selected_runs],
                  per_group={group: _statistics([case for case in cases if case["group_id"] == group]) for group in groups})
    totals = {key: float(sum(case["preparation_timing_seconds"][key] for case in cases))
              for key in ("native_inference_or_cache", "matching_or_cache", "candidate_joint", "candidate_refit", "candidate_total")}
    result["timing_seconds"] = {"native_inference": totals["native_inference_or_cache"] if fresh else 0.,
        "matching_inference": totals["matching_or_cache"] if fresh else 0.,
        "native_cache_io": 0. if fresh else totals["native_inference_or_cache"],
        "matches_cache_io": 0. if fresh else totals["matching_or_cache"],
        "candidate_joint": totals["candidate_joint"], "candidate_refit": totals["candidate_refit"],
        "candidate_total": totals["candidate_total"],
        "whole_jobs_sum": float(sum(summary["wall_seconds"] for _, summary, _ in selected_runs))}
    return result


def aggregate_final(runs, *, run_paths=None):
    root = Path(runs).resolve()
    if run_paths is None:
        run_paths = {f"{backbone}_{cohort}": root / f"{'fresh' if cohort in FRESH else 'final'}_{backbone}_{cohort}_v2"
                     for backbone in ("map", "pi3x") for cohort in COHORTS}
    if set(run_paths) != set(ROSTER):
        raise ValueError("explicit run paths must name the complete ten-job roster")
    paths = {key: Path(path) if Path(path).is_absolute() else root / path for key, path in run_paths.items()}
    loaded, method_lock = {}, None
    for backbone in ("map", "pi3x"):
        for cohort in COHORTS:
            key = f"{backbone}_{cohort}"
            summary, cases, lock = _load_final(paths[key], backbone, cohort)
            if method_lock is not None and lock != method_lock:
                raise ValueError("locked method/protocol differs across final jobs")
            method_lock = lock
            loaded[key] = paths[key], summary, cases
    for cohort in COHORTS:
        memberships = [{(case["case_id"], case["input_id"], case["group_id"]) for case in loaded[f"{backbone}_{cohort}"][2]}
                       for backbone in ("map", "pi3x")]
        if memberships[0] != memberships[1]:
            raise ValueError(f"backbone input/group roster mismatch for {cohort}")
    per_run, combined = {}, {}
    for backbone in ("map", "pi3x"):
        for cohort in COHORTS:
            key = f"{backbone}_{cohort}"
            per_run[key] = _cohort(backbone, cohort, [loaded[key]])
            if cohort in OLD_COUNTS:
                combined[key] = per_run[key]
        combined[f"{backbone}_fresh_tum"] = _cohort(backbone, "fresh_tum", [loaded[f"{backbone}_{cohort}"] for cohort in FRESH])
    return {"schema": "geometryten.final.aggregate.v1", "status": "complete", "method_lock": method_lock,
            "runs": per_run, "cohorts": combined, "methods": list(METHODS), "metrics": list(METRICS),
            "aggregation": {"absolute": "equal physical-group means; fresh far and teddy each weight one half",
                "paired": "method minus reference; mean/median/p95 over windows, plus equal-group mean",
                "percent_gain": "ratio of equal-group means, never mean percentage changes",
                "relative_worsening": ">5% only among nonzero-reference pairs; zero-reference rows retained",
                "method": "fixed candidate_warm_transfer, no metric-wise selection",
                "exposure": "old CAL/TUM previously observed; fresh TUM separate; DEV excluded",
                "timing": "native/matcher forward or cache I/O separated; whole-job sum is compute time, not parallel elapsed time",
                "rotation": "original score unchanged; uniform SO(3)-projected relative rotation is separate"}}


def render_markdown(document):
    lines = ["# Locked final evidence", "", "Complete ten-job roster. Old CAL/TUM remain previously observed; fresh TUM is separate from DEV and old TUM.",
             "The fixed candidate is warm transfer. Original and uniform SO(3)-projected rotation are both retained.", "",
             "## Equal-group means", "", "| Cohort / phase | Method | Raw depth rel. | Aligned depth rel. | R deg | SO(3) R deg | Raw T m | Aligned T m | Shared T m | Point rel. |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = ("depth_raw_abs_rel", "depth_scale_aligned_abs_rel", "pose_rotation_deg", "pose_rotation_so3_projected_deg",
             "pose_raw_translation_m", "pose_scale_aligned_translation_m", "shared_scale_translation_m", "shared_scale_point_relative_error")
    for name, cohort in document["cohorts"].items():
        for method in METHODS:
            values = cohort["absolute_equal_group_means"][method]
            lines.append(f"| {name} / {cohort['evaluation_phase']} | {method} | " + " | ".join(dense._fmt(values[key]) for key in order) + " |")
    lines += ["", "## Recording means", "", "| Cohort | Recording | Windows | Method | Point rel. | Shared T m | Original R deg | SO(3) R deg |",
              "|---|---|---:|---|---:|---:|---:|---:|"]
    for name, cohort in document["cohorts"].items():
        for group, record in cohort["per_group"].items():
            for method in METHODS:
                values = record["absolute_equal_group_means"][method]
                lines.append(f"| {name} | {group} | {record['windows']} | {method} | " + " | ".join(dense._fmt(values[key]) for key in
                    ("shared_scale_point_relative_error", "shared_scale_translation_m", "pose_rotation_deg", "pose_rotation_so3_projected_deg")) + " |")
    lines += ["", "## Fixed-candidate paired contrasts", "", "Deltas are candidate minus reference. Gains are ratios of equal-group means. Median/p95 use every paired window.", "",
              "| Cohort | Contrast | Metric | Group delta | Mean delta | Median | p95 | Gain % | >5% worsening n/N |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, cohort in document["cohorts"].items():
        for contrast, metrics in cohort["contrasts"].items():
            for metric, paired in metrics.items():
                values = " | ".join(dense._fmt(paired[key]) for key in
                    ("group_balanced_mean_delta", "mean_delta", "median_delta", "p95_delta", "percent_gain_from_equal_group_means"))
                lines.append(f"| {name} | {contrast} | {metric} | {values} | {paired['relative_worsening_over_5_percent_count']}/{paired['relative_worsening_applicable_pairs']} |")
    lines += ["", "## Fallback and timing accounting", ""]
    for name, run in document["runs"].items():
        fallback = ", ".join(f"{method}={item['count']}" for method, item in run["fallback"].items())
        timing = ", ".join(f"{key}={value:.6g}s" for key, value in run["timing_seconds"].items())
        lines += [f"- {name}: {run['windows']} windows, {run['groups']} groups; {fallback}. {timing}."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--run-paths", type=Path, help="Explicit full ten-key JSON mapping to approved attempt directories")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        document = aggregate_final(args.runs, run_paths=dense._read(args.run_paths) if args.run_paths else None)
    except FileNotFoundError as error:
        print(json.dumps({"status": "pending", "reason": str(error)}))
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.report.write_text(render_markdown(document), encoding="utf-8")
    print(json.dumps({"status": "complete", "runs": len(document["runs"]), "cohorts": len(document["cohorts"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
