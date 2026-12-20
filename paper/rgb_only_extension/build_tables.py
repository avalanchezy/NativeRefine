"""Build R3 tables from completed local jobs or a portable evidence JSON; no inference."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
POINT = "shared_scale_point_relative_error"
TRANS = "shared_scale_translation_m"
ARMS = ("native", "ba_refit", "no_nuisance_refit", "native_refine")
LABELS = dict(zip(ARMS, ("Native", "BA + refit", "No nuisance + refit", "NativeRefine")))
MODELS = {"vggt": "VGGT", "da3": "DA3"}
JOBS = ("nusc33", "tart320", "tum_observed155", "tum_far15", "tum_teddy77")
COHORTS = (
    ("nuScenes DEV", (("nusc33", "DEV"),)),
    ("TartanAir DEV", (("tart320", "DEV"),)),
    ("nuScenes CAL", (("nusc33", "CAL"),)),
    ("TartanAir CAL", (("tart320", "CAL"),)),
    ("TUM observed", (("tum_observed155", "TEST_NEW"),)),
    ("TUM fresh", (("tum_far15", "TEST_NEW"), ("tum_teddy77", "TEST_NEW"))),
)
JOB_LABELS = dict(zip(JOBS, ("nuScenes (33)", "TartanAir (320)", "TUM observed (155)",
                           "TUM far (15)", "TUM teddy (77)")))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def mean_groups(groups):
    """Give each physical group one vote, irrespective of its window count."""
    return {arm: {metric: mean(group[arm][metric] for group in groups)
                  for metric in groups[0][arm]} for arm in groups[0]}


def case_metrics(case):
    return {arm: {
        POINT: result["coherent_metrics"][POINT],
        TRANS: result["coherent_metrics"][TRANS],
        "rotation_deg": result["rotation"]["mean_deg"],
        "sa_translation_m": result["scores"]["one_window_aligned"]["pose_scale_aligned_translation_m"],
        "depth_absrel": result["scores"]["one_window_aligned"]["depth_scale_aligned_abs_rel"],
    } for arm, result in case["results"].items()}


def aggregate_cases(cases):
    groups = sorted({case["group_id"] for case in cases})
    group_means = [mean_groups([case_metrics(case) for case in cases if case["group_id"] == group])
                   for group in groups]
    return mean_groups(group_means)


def native_stats(rows):
    cold = [row["native_forward_seconds"] for row in rows if row["first_forward_includes_model_load"]]
    warm = [row["native_forward_seconds"] for row in rows if not row["first_forward_includes_model_load"]]
    assert len(cold) == 1
    return {"cold_seconds": cold[0], "cold_calls": 1, "warm_windows": len(warm),
            "warm_mean_seconds": mean(warm), "warm_median_seconds": median(warm),
            "peak_allocated_mib": max(row["peak_allocated_mib"] for row in rows)}


def build_evidence(project):
    project = Path(project).resolve()
    runs = project / "revision_r3/local_runs/v1"
    relative = lambda path: path.relative_to(project).as_posix()
    jobs, raw, runtime, models = [], {}, [], {}
    for backbone in MODELS:
        for suffix in JOBS:
            name = f"{backbone}_{suffix}"
            job = runs / name
            evaluation = job / ("evaluation_recovered_v1" if name == "vggt_nusc33" else "evaluation")
            summary = read(evaluation / "summary.json")
            cases = read(evaluation / "per_case_scores.json")["cases"]
            config = read(evaluation / "run_config.json")
            roster_path = Path(config["expected_roster"])
            roster = read(roster_path)
            native_path = job / "native/staging.json"
            matching_path = runs / f"vggt_{suffix}/matches/staging.json"
            native, matching = read(native_path), read(matching_path)
            assert summary["status"] == native["status"] == matching["status"] == "complete"
            assert summary["full_cohort_reportable"] and not summary["smoke_only"]
            assert summary["windows"] == len(cases) == len(native["rows"]) == len(matching["rows"])
            assert {case["case_id"] for case in cases} == set(roster["ids"])
            assert {row["id"] for row in native["rows"]} == set(roster["ids"])
            assert {row["id"] for row in matching["rows"]} == set(roster["ids"])
            if name != "vggt_nusc33":
                assert config["seed"] == 42 and config["stage1_steps"] == 320 and config["refit_steps"] == 80
                assert not config["selection_uses_results"]
            assert all(case["preparation"]["stage1_steps"] == 320 and case["preparation"]["refit_steps"] == 80
                       for case in cases)
            assert not native["gt_used"] and not matching["gt_used"]
            assert all(not case["preparation"]["gt_in_prediction"] for case in cases)
            assert all(case["calibration"] == "predicted" for case in cases)
            for role, role_summary in summary["by_role"].items():
                selected = [case for case in cases if case["role"] == role]
                metrics = aggregate_cases(selected)
                for arm in metrics:
                    for metric, value in metrics[arm].items():
                        assert math.isclose(value, role_summary["equal_group"][arm][metric], rel_tol=0.0, abs_tol=1e-12)
            methods = summary["methods"]
            diagnostics = {}
            for arm in methods:
                records = [case["preparation"]["methods"][arm] for case in cases]
                diagnostics[arm] = {
                    "complete": sum(row["status"] == "complete" for row in records),
                    "fallbacks": sum(row["status"] != "complete" for row in records),
                    "steps_completed": dict(Counter(str(row["steps"]) for row in records if "steps" in row)),
                    "compact_replay_exact": sum(row.get("compact_replay_exact", False) for row in records),
                    "mean_seconds": mean(row["seconds"] + row.get("solver_seconds", 0) for row in records),
                }
            diagnostics["native"]["runtime_kind"] = ", ".join(sorted({
                case["preparation"]["native_runtime_kind"] for case in cases}))
            ba_reports = Counter(case["preparation"]["methods"]["ba_refit"]["solver_report"].split("Termination: ")[-1]
                                 for case in cases)
            assets = config["model_assets"]
            models.setdefault(backbone, {key: assets[key] for key in ("repo_id", "revision", "source_commit")})
            for field in ("evaluation_hw", "forward_processed_hw"):
                grids = {tuple(grid) for grid in models[backbone].get(field, [])}
                grids.update(tuple(row[field]) for row in native["rows"])
                models[backbone][field] = [list(grid) for grid in sorted(grids)]
            models[backbone]["official_preprocess"] = native["rows"][0]["official_preprocess"]
            source = {
                "summary": relative(evaluation / "summary.json"),
                "per_case_scores": relative(evaluation / "per_case_scores.json"),
                "run_config": relative(evaluation / "run_config.json"),
                "roster": relative(roster_path),
                "native_staging": relative(native_path),
                "matching_staging": relative(matching_path),
            }
            if name == "vggt_nusc33":
                source["recovery"] = relative(evaluation / "recovery.json")
                source["prediction_source"] = relative(job / "evaluation/predictions")
                source["seed_42_runner"] = "revision_r3/extension_runner.py"
            jobs.append({"job": name, "backbone": backbone, "windows": len(cases),
                         "diagnostics": diagnostics, "ba_termination": dict(ba_reports), "sources": source})
            refine = [case["preparation"]["methods"]["native_refine"] for case in cases]
            runtime.append({
                "job": name, "backbone": backbone, "cohort": JOB_LABELS[suffix], "windows": len(cases),
                "native": {**native_stats(native["rows"]), "source": relative(native_path)},
                "matching": {"mean_seconds": mean(row["seconds"] for row in matching["rows"]),
                             "median_seconds": median(row["seconds"] for row in matching["rows"]),
                             "peak_allocated_mib": max(row["peak_allocated_mib"] for row in matching["rows"]),
                             "source": relative(matching_path), "reused": backbone == "da3"},
                "refinement": {"mean_seconds": mean(row["seconds"] for row in refine),
                               "median_seconds": median(row["seconds"] for row in refine),
                               "min_seconds": min(row["seconds"] for row in refine),
                               "max_seconds": max(row["seconds"] for row in refine),
                               "steps_completed": dict(Counter(str(row["steps"]) for row in refine)),
                               "peak_allocated_mib": None,
                               "source": relative(evaluation / "per_case_scores.json")},
            })
            raw[backbone, suffix] = (summary, cases, source)

    cohorts = []
    for label, components in COHORTS:
        for backbone in MODELS:
            selected, groups, sources = [], [], []
            for suffix, role in components:
                summary, cases, source = raw[backbone, suffix]
                selected.extend(case for case in cases if case["role"] == role)
                groups.extend(summary["by_role"][role]["per_group"].values())
                sources.append({"summary": source["summary"], "role": role})
            metrics = mean_groups(groups)
            comparisons = {}
            for reference in ARMS[:-1]:
                comparisons[reference] = {
                    metric: {"equal_group_delta": metrics["native_refine"][metric] - metrics[reference][metric],
                             "relative_reduction_percent": 100 * (1 - metrics["native_refine"][metric] / metrics[reference][metric]),
                             "improved_windows": sum(case["results"]["native_refine"]["coherent_metrics"][metric]
                                                      < case["results"][reference]["coherent_metrics"][metric]
                                                      for case in selected)}
                    for metric in (POINT, TRANS)}
            cohorts.append({"cohort": label, "backbone": backbone, "windows": len(selected),
                            "groups": len(groups), "metrics": metrics, "comparisons": comparisons,
                            "sources": sources})
    counts = {}
    for reference in ARMS[:-1]:
        wins = [(row["metrics"]["native_refine"][POINT] < row["metrics"][reference][POINT],
                 row["metrics"]["native_refine"][TRANS] < row["metrics"][reference][TRANS]) for row in cohorts]
        counts[reference] = {"point": sum(p for p, t in wins), "translation": sum(t for p, t in wins),
                             "both": sum(p and t for p, t in wins), "cells": len(wins)}
    coverage = {"windows_per_backbone": {backbone: sum(row["windows"] for row in jobs if row["backbone"] == backbone)
                                          for backbone in MODELS},
                "completed_jobs": len(jobs), "unique_frozen_windows": 600,
                "total_backbone_windows": sum(row["windows"] for row in jobs),
                "fallbacks_all_saved_arms": sum(d["fallbacks"] for row in jobs for d in row["diagnostics"].values()),
                "compact_replay_exact": sum(d["compact_replay_exact"] for row in jobs for d in row["diagnostics"].values())}
    return {"protocol": {"calibration": "fixed native predicted K; GT K used only for scoring",
                         "seed": 42, "joint_steps": 320, "refit_steps": 80,
                         "accuracy_aggregation": "equal physical-group means; TUM fresh is (far + teddy) / 2",
                         "time_aggregation": "window-weighted means within each complete job",
                         "point_units": "relative", "translation_source_units": "m", "translation_table_units": "cm",
                         "rotation_units": "degrees", "result_based_exclusions": False,
                         "source": "revision_r3/PROTOCOL.md"},
            "runtime_scope": {
                "hardware": "NVIDIA GeForce RTX 5070 Ti; 16,303 MiB device memory",
                "hardware_record": "revision_r3/LOCAL_EXECUTION.md",
                "native": "Synchronized adapter.predict call; first call includes model load; excludes NPZ write.",
                "native_diagnostic": "jobs[].diagnostics.native records evaluation cache-load time, not forward inference; runtime[].native contains the actual staged inference measurements.",
                "matching": "Synchronized RGB matching; excludes initial matcher construction and NPZ write; DA3 reuses VGGT RGB caches.",
                "refinement": "Recorded full 320+80 optimization time; excludes matching, outer prediction export and scoring.",
                "memory": "Maximum recorded allocated tensor MiB, not total device utilization; refiner peak was not recorded.",
                "interpretation": "Single local stage observations, not repeated end-to-end latency or a cross-GPU speed comparison.",
                "stage_code": "revision_r3/stage_local.py", "refinement_code": "revision_r3/extension_runner.py"},
            "models": models, "coverage": coverage, "improvement_counts": counts,
            "cohorts": cohorts, "runtime": runtime, "jobs": jobs}


def formatted(values, digits):
    """Bold all minima at displayed precision, so rounding cannot hide a tie."""
    text = [f"{value:.{digits}f}" for value in values]
    minimum = min(float(value) for value in text)
    return [r"\textbf{" + value + "}" if float(value) == minimum else value for value in text]


def table(caption, label, columns, header, rows, size="small"):
    return "\n".join([r"\begin{table*}[t]", "\\centering\\" + size,
                      r"\setlength{\tabcolsep}{3pt}", r"\caption{" + caption + "}",
                      r"\label{" + label + "}", r"\begin{tabular}{" + columns + "}",
                      r"\toprule", *header, r"\midrule", *rows,
                      r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def emit(evidence, evidence_dir, table_dir):
    evidence_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    main_arms = ("native", "ba_refit", "native_refine")
    for row in evidence["cohorts"]:
        metrics = row["metrics"]
        values = formatted([metrics[arm][POINT] for arm in main_arms], 4)
        values += formatted([100 * metrics[arm][TRANS] for arm in main_arms], 2)
        rows.append(" & ".join([row["cohort"], MODELS[row["backbone"]], *values]) + r" \\")
    main = table(
        "Predicted-K transfer without backbone-specific tuning: NativeRefine reduces shared-scale point error in "
        "9/12 cohort--model cells versus native and 10/12 versus BA+refit. "
        "Each backbone uses all 600 frozen windows and the same 320+80 updates. "
        "Equal physical-group means; far and teddy have equal weight in fresh TUM. Bold: best displayed values and ties.",
        "tab:r3-predicted-k", "llrrrrrr", [
            r"Cohort & Model & \multicolumn{3}{c}{Shared-scale point relative $\downarrow$} & \multicolumn{3}{c}{Shared-scale $T$ (cm) $\downarrow$} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r" & & Native & BA+refit & Ours & Native & BA+refit & Ours \\",
        ], rows)
    (table_dir / "main_predicted_k.tex").write_text(main, encoding="utf-8")
    for backbone, model in MODELS.items():
        rows = []
        for row in evidence["cohorts"]:
            if row["backbone"] != backbone:
                continue
            metrics = row["metrics"]
            columns = [formatted([metrics[arm][POINT] for arm in ARMS], 4),
                       formatted([100 * metrics[arm][TRANS] for arm in ARMS], 2),
                       formatted([metrics[arm]["rotation_deg"] for arm in ARMS], 3)]
            for index, arm in enumerate(ARMS):
                cohort = row["cohort"] if index == 0 else ""
                rows.append(" & ".join([cohort, LABELS[arm], *(column[index] for column in columns)]) + r" \\")
            rows.append(r"\addlinespace[2pt]")
        content = table(
            model + " fixed-predicted-K transfer on all 600 frozen windows. The matched no-nuisance arm fixes "
            r"$\ell=0$ during Stage 1 and uses its own warm-start Stage 2. "
            "All four arms share native predictions, K and RGB matches within each window. "
            "P is shared-scale point error; ST uses the same fitted scale; R is rotation. "
            "Equal physical-group means; bold marks displayed minima and ties.",
            f"tab:r3-{backbone}", "llrrr", [
                r"Cohort & Method & P relative $\downarrow$ & ST (cm) $\downarrow$ & R ($^\circ$) $\downarrow$ \\",
            ], rows, "scriptsize")
        (table_dir / f"appendix_predicted_k_{backbone}.tex").write_text(content, encoding="utf-8")
    rows = []
    for row in evidence["runtime"]:
        n, m, r = row["native"], row["matching"], row["refinement"]
        match = f"{m['mean_seconds']:.3f}" + (r"$^\dagger$" if m["reused"] else "")
        rows.append(" & ".join([row["cohort"], MODELS[row["backbone"]], f"{n['cold_seconds']:.3f}",
                                f"{n['warm_mean_seconds']:.3f}", match, f"{r['mean_seconds']:.3f}",
                                f"{n['peak_allocated_mib']:.0f}", f"{m['peak_allocated_mib']:.0f}"]) + r" \\")
    content = table(
        "Local stage costs on one RTX 5070 Ti (16 GB). Cold native is the single first call including model load; "
        "warm native averages the other windows. Matching and full 320+80 refinement are window-mean seconds. "
        r"$\dagger$: DA3 reuses the corresponding measured RGB-match cache, not a second matching run. "
        "Peaks are allocated tensor MiB for native/matching; refiner peak was not recorded. "
        "These separate stages exclude outer export/scoring and are not measured end-to-end latency.",
        "tab:r3-runtime", "llrrrrrr", [
            r"Cohort ($n$) & Model & \multicolumn{4}{c}{Time per window (s)} & \multicolumn{2}{c}{Peak (MiB)} \\",
            r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}",
            r" & & Native cold & Native warm & Matching & Refiner & Native & Matcher \\",
        ], rows, "scriptsize")
    (table_dir / "runtime.tex").write_text(content, encoding="utf-8")
    (evidence_dir / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    (evidence_dir / "EVIDENCE.md").write_text(markdown(evidence), encoding="utf-8")


def markdown(evidence):
    lines = ["# R3 paper evidence", "", "Generated only from completed frozen local jobs. No inference, optimization, "
             "new selection, exclusions, or hashes are performed by this generator. Paths are project-relative; "
             "raw recording and case identities are not copied into this report.", "",
             "## Coverage and protocol", "", json.dumps(evidence["coverage"], indent=2), "",
             "Seed 42; fixed predicted K; 320 joint + 80 refit updates. Accuracy uses equal physical groups; "
             "fresh TUM is the average of its far15 and teddy77 recording means. Timing uses window means. "
             "All source summary means were checked against per-case scores. Native and matching memberships "
             "were checked against each frozen roster. VGGT nuScenes used recovered scoring of unchanged saved "
             "predictions; its original failure and recovery record remain intact. Its recovered run_config "
             "does not contain a seed field: seed 42 comes from the fixed run_rows implementation and protocol, "
             "while 320+80 steps are checked in every saved preparation.", "",
             "## Strict raw-value improvements", "", "| Reference | Point | Shared-scale T | Both |",
             "| --- | ---: | ---: | ---: |"]
    for arm, counts in evidence["improvement_counts"].items():
        lines.append(f"| {LABELS[arm]} | {counts['point']}/12 | {counts['translation']}/12 | {counts['both']}/12 |")
    lines += ["", "These are descriptive cohort-model cells, not independent statistical replicates. "
              "Displayed-value ties are bold in tables; improvement counts use unrounded values.", "",
              "## All four arms, with no outcome filtering", "",
              "| Cohort | Backbone | Windows / groups | Method | P relative | ST cm | R degrees |",
              "| --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for row in evidence["cohorts"]:
        for arm in ARMS:
            m = row["metrics"][arm]
            lines.append(f"| {row['cohort']} | {MODELS[row['backbone']]} | {row['windows']} / {row['groups']} "
                         f"| {LABELS[arm]} | {m[POINT]:.6f} | {100*m[TRANS]:.6f} | {m['rotation_deg']:.6f} |")
    lines += ["", "## Local stage costs", "",
              "| Job | Cold native s | Warm native s (n) | Matching s | Refiner s | Native / matcher MiB |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in evidence["runtime"]:
        n, m, r = row["native"], row["matching"], row["refinement"]
        lines.append(f"| {row['job']} | {n['cold_seconds']:.6f} | {n['warm_mean_seconds']:.6f} ({n['warm_windows']}) "
                     f"| {m['mean_seconds']:.6f}{' reused' if m['reused'] else ''} | {r['mean_seconds']:.6f} "
                     f"| {n['peak_allocated_mib']:.2f} / {m['peak_allocated_mib']:.2f} |")
    lines += ["", *[f"- {value}" for key, value in evidence["runtime_scope"].items()
                     if key not in ("stage_code", "refinement_code", "hardware_record")], "",
              "## Provenance and solver outcomes", ""]
    for row in evidence["jobs"]:
        lines += [f"### {row['job']}", "", f"Windows: {row['windows']}; BA termination: "
                  + ", ".join(f"{key}={value}" for key, value in row["ba_termination"].items()) + ". "
                  "NO_CONVERGENCE outputs are retained and are not described as solver convergence.", ""]
        lines += [f"- {key}: `{value}`" for key, value in row["sources"].items()]
        lines.append("")
    lines += ["## Reproduce", "", "From the project root:", "", "```text",
              "python revision_r3/paper_evidence/build_tables.py",
              "python -m unittest discover -s revision_r3/paper_evidence -p test_build_tables.py -v", "```", "",
              "For a portable scalar/table package without raw local runs:", "", "```text",
              "python build_tables.py --evidence evidence.json --output-dir regenerated",
              "python -m unittest discover -s . -p test_build_tables.py -v", "```", "",
              "This portable command regenerates four tables and the evidence report, not model inference "
              "or a raw-data rescore. The full-local integration test is skipped when raw local_runs are absent.", "",
              "The JSON retains every saved arm (including both joint-stage diagnostics), all five metrics, "
              "strict paired changes, window improvement counts, source paths, timings, step counts, fallbacks, "
              "replay checks and BA termination counts. The paper displays four matched final arms. "
              "Known-K R2 tables are not modified.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=HERE.parents[1])
    parser.add_argument("--evidence", type=Path, help="Use portable scalar evidence instead of raw local runs")
    parser.add_argument("--output-dir", type=Path, help="Write evidence and tables/ under this directory")
    args = parser.parse_args()
    if args.evidence and not args.output_dir:
        parser.error("--evidence requires --output-dir")
    evidence = read(args.evidence) if args.evidence else build_evidence(args.project)
    evidence_dir = args.output_dir or args.project / "revision_r3/paper_evidence"
    table_dir = args.output_dir / "tables" if args.output_dir else args.project / "paper/tables/r3"
    emit(evidence, evidence_dir, table_dir)
    print(json.dumps({"coverage": evidence["coverage"], "improvement_counts": evidence["improvement_counts"]}, indent=2))
