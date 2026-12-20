"""Build fixed NativeRefine manuscript tables only from complete approved aggregates."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

import aggregate_final_evidence as final_helper
import analyze_dense_controls as dev_helper

HERE = Path(__file__).resolve().parent
METRICS = dev_helper._metrics
POINT = "shared_scale_point_relative_error"
ST = "shared_scale_translation_m"
SO3 = "pose_rotation_so3_projected_deg"
SAT = "pose_scale_aligned_translation_m"
PRIMARY = ("native", "ba_native_refit", "candidate_warm_transfer")
MODELS = {"map": "MapAnything", "pi3x": "Pi3X"}
COHORT_LABELS = {"nusc_dev": "nuScenes DEV", "tart_dev": "TartanAir DEV", "nusc_cal": "nuScenes CAL",
                 "tart_cal": "TartanAir CAL", "tum_observed": "TUM observed", "fresh_tum": "TUM fresh"}
METHOD_LABELS = {"native": "Native", "centered_joint": "Centered joint", "ba_native_depth": "BA + native depth",
    "ba_native_refit": "BA + refit", "candidate_native_depth": "Ours cameras + native depth",
    "candidate_native_refit": "Ours cameras + cold refit", "candidate_warm_transfer": "NativeRefine"}
ABLATION = ("soft_joint", "soft_transfer", "centered_joint", "centered_transfer")
ABLATION_LABELS = ("Soft joint", "Soft transfer", "Centered joint", "Centered transfer")


def format_value(value, metric):
    if value is None:
        return "--"
    if not np.isfinite(value):
        raise ValueError(f"nonfinite table value: {metric}")
    scale, digits = (100., 2) if metric in (ST, SAT, "pose_raw_translation_m") else (1., 3 if metric in (SO3, "pose_rotation_deg", "seconds") else 4)
    text = f"{float(value) * scale:.{digits}f}"
    return f"{0.:.{digits}f}" if float(text) == 0. else text


def best_cells(values, metric):
    cells = [format_value(value, metric) for value in values]
    finite = [float(cell) for cell in cells if cell != "--"]
    best = min(finite) if finite else None
    return [r"\textbf{" + cell + "}" if cell != "--" and float(cell) == best else cell for cell in cells]


def _table(caption, label, columns, header, rows, *, font="scriptsize"):
    return "\n".join([r"\begin{table*}[t]", "\\centering\\" + font, r"\setlength{\tabcolsep}{3pt}",
        r"\caption{" + caption + "}", r"\label{tab:" + label + "}", r"\begin{tabular}{" + columns + "}",
        r"\toprule", *header, r"\midrule", *(" & ".join(row) + r" \\" for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def _number(value, label):
    value = METRICS._number(value)
    if value is None:
        raise ValueError(f"missing required table evidence: {label}")
    return value


def _prepare(dev, final, rotation, scale_cases):
    expected_final = {f"{model}_{cohort}" for model in MODELS for cohort in (*final_helper.OLD_COUNTS, "fresh_tum")}
    expected_dev = {f"{domain}_{model}_dev" for model in MODELS for domain in ("nusc", "tart")}
    if final.get("status") != "complete" or set(final.get("cohorts", {})) != expected_final or set(final.get("runs", {})) != set(final_helper.ROSTER):
        raise ValueError("complete approved ten-run FINAL_AGGREGATE is required before publication tables")
    if dev.get("status") != "complete" or set(dev.get("cohorts", {})) != expected_dev:
        raise ValueError("all four complete DEV cohorts are required")
    if not rotation.get("convention"):
        raise ValueError("uniform DEV SO(3) diagnostic convention is required")
    records, ablations = [], {}
    for cohort in COHORT_LABELS:
        for model in MODELS:
            if cohort.endswith("_dev"):
                domain = cohort.split("_")[0]
                source = deepcopy(dev["cohorts"][f"{domain}_{model}_dev"])
                source["evaluation_phase"] = "development"
                key = f"{model}/{domain}"
                cases = scale_cases[key]
                if len(cases) != len(source["case_ids"]) or {case["case_id"] for case in cases} != set(source["case_ids"]) or any(case.get("role") != "DEV" for case in cases):
                    raise ValueError(f"DEV ablation source membership mismatch: {key}")
                diag = rotation.get("cohorts", {}).get(key, {})
                if diag.get("case_count") != source["windows"] or diag.get("group_count") != source["groups"] or diag.get("role") != "DEV":
                    raise ValueError(f"DEV SO(3) source counts/role mismatch: {key}")
                for method, values in source["absolute_equal_group_means"].items():
                    values[SO3] = _number(diag.get("equal_group_means_deg", {}).get(method), f"{key}/{method}/SO3")
                source["absolute_equal_group_means"]["centered_joint"] = {
                    metric: METRICS._equal_group_mean([METRICS._record(case["case_id"], case["group_id"],
                        {metric: _number(METRICS._metric(case, "centered_joint", metric), f"{key}/joint/{metric}")}) for case in cases], metric)
                    for metric in dev_helper.METRICS}
                source["absolute_equal_group_means"]["centered_joint"][SO3] = diag.get("equal_group_means_deg", {}).get("centered_joint")
                # DEV aggregate already has paired tails; its original schema lacks the window mean.
                for metric in (POINT, ST):
                    source["contrasts"]["warm_vs_native"][metric]["mean_delta"] = float(np.mean([
                        METRICS._metric(case, "centered_transfer", metric) - METRICS._metric(case, "native", metric) for case in cases]))
                ablations[(cohort, model)] = {arm: {metric: METRICS._equal_group_mean([
                    METRICS._record(case["case_id"], case["group_id"], {metric: _number(METRICS._metric(case, arm, metric), f"{key}/{arm}/{metric}")})
                    for case in cases], metric) for metric in (POINT, ST)} for arm in ABLATION}
            else:
                source = deepcopy(final["cohorts"][f"{model}_{cohort}"])
                expected_phase = "fresh_frozen" if cohort == "fresh_tum" else "previously_observed"
                if source.get("evaluation_phase") != expected_phase:
                    raise ValueError(f"incorrect evidence exposure: {model}/{cohort}")
            for method in PRIMARY:
                for metric in (POINT, ST, SO3, SAT):
                    _number(source["absolute_equal_group_means"][method].get(metric), f"{model}/{cohort}/{method}/{metric}")
            records.append((cohort, model, source))
    return records, ablations


def build_tables(dev, final, rotation, scale_cases):
    records, ablations = _prepare(dev, final, rotation, scale_cases)
    tables = {}
    for filename, label, metrics, caption, headings in (
        ("main_reconstruction.tex", "main-reconstruction", (POINT, ST),
         "NativeRefine improves both shared-scale errors in 10/12 cohort--model cells versus native and in 10/12 versus BA+refit. Point error is relative; translation uses the same fitted scale and is reported in cm. Equal physical-group means give far and teddy equal weight in fresh TUM. Bold marks the best displayed values, including ties.",
         (r"Shared-scale point relative $\downarrow$", r"Shared-scale $T$ (cm) $\downarrow$")),
        ("main_cameras.tex", "main-cameras", (SO3, SAT),
         "Camera metrics separate rotation accuracy from scale-aligned translation accuracy across the twelve cohort--model cells. Rotation projects predicted and GT relative rotations to SO(3); SA T denotes independently scale-aligned translation. Lower is better; best displayed values and ties are bold.",
         (r"SO(3) rotation ($^\circ$) $\downarrow$", r"SA $T$ (cm) $\downarrow$")),
    ):
        rows = []
        for cohort, model, source in records:
            cells = [cell for metric in metrics for cell in best_cells([source["absolute_equal_group_means"][method][metric] for method in PRIMARY], metric)]
            rows.append([COHORT_LABELS[cohort], MODELS[model], *cells])
        header = ["Cohort & Model & " + " & ".join(r"\multicolumn{3}{c}{" + title + "}" for title in headings) + r" \\",
                  r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}", r" & & Native & BA+refit & Ours & Native & BA+refit & Ours \\"]
        tables[filename] = _table(caption, label, "llrrrrrr", header, rows, font="small")
    rows = []
    for model in MODELS:
        for sequence, name in (("nostructure_texture_far", "Far"), ("teddy", "Teddy")):
            source = final["runs"][f"{model}_{sequence}"]
            cells = [cell for metric in (POINT, ST) for cell in best_cells([source["absolute_equal_group_means"][method][metric] for method in PRIMARY], metric)]
            rows.append([name, MODELS[model], str(source["windows"]), *cells])
    tables["fresh_recordings.tex"] = _table("Recording-level results show the contributions to the equal-recording fresh TUM summary. Shared-scale point error is relative; shared-scale translation T is in cm. N counts windows. Best displayed values and ties are bold.",
        "fresh-recordings", "llrrrrrrr", [r"Recording & Model & $N$ & \multicolumn{3}{c}{Shared point relative $\downarrow$} & \multicolumn{3}{c}{Shared $T$ (cm) $\downarrow$} \\",
        r" & & & Native & BA+refit & Ours & Native & BA+refit & Ours \\"], rows)
    rows = []
    for (cohort, model), values in ablations.items():
        point = best_cells([values[arm][POINT] for arm in ABLATION], POINT)
        trans = best_cells([values[arm][ST] for arm in ABLATION], ST)
        rows.append([COHORT_LABELS[cohort], MODELS[model], *(cell for pair in zip(point, trans) for cell in pair)])
    tables["ablation_2x2.tex"] = _table(r"The DEV $2\times2$ ablation separates nuisance centering from warm depth transfer. All arms use 320 joint updates; transfer adds 80 depth updates. P is shared-scale point-relative error; ST is shared-scale translation in cm. Results are equal-group means under the same four-arm comparison in every cohort.",
        "ablation-2x2", "llrrrrrrrr", ["Cohort & Model & " + " & ".join(r"\multicolumn{2}{c}{" + label + "}" for label in ABLATION_LABELS) + r" \\",
        r" & & P $\downarrow$ & ST $\downarrow$ & P $\downarrow$ & ST $\downarrow$ & P $\downarrow$ & ST $\downarrow$ & P $\downarrow$ & ST $\downarrow$ \\"], rows, font="small")
    appendix_metrics = ("depth_raw_abs_rel", "depth_scale_aligned_abs_rel", "pose_rotation_deg", SO3, SAT, POINT, ST)
    for cohort in COHORT_LABELS:
        rows = []
        missing_joint = False
        for _, model, source in (record for record in records if record[0] == cohort):
            values = source["absolute_equal_group_means"]
            cells = {metric: best_cells([values[method].get(metric) for method in final_helper.METHODS], metric) for metric in appendix_metrics}
            missing_joint |= values["centered_joint"].get(SO3) is None
            for index, method in enumerate(final_helper.METHODS):
                rows.append([MODELS[model], METHOD_LABELS[method], *(cells[metric][index] for metric in appendix_metrics)])
        note = " Joint SO(3) diagnostic unavailable (--)." if missing_joint else ""
        caption = f"{COHORT_LABELS[cohort]}: depth, camera, and shared-scale errors resolve the effects of the seven method variants. D denotes depth, R rotation, T translation, and P point error; SA means independently scale-aligned, while shared P and T use one common scale. Results are equal-group means; best displayed values and ties are bold." + note
        tables[f"appendix_{cohort}.tex"] = _table(caption, f"appendix-{cohort.replace('_', '-')}", "llrrrrrrr",
            [r"Model & Method & Raw D & SA D & Orig. R & SO(3) R & SA T & Shared P & Shared T \\",
             r" & & AbsRel $\downarrow$ & AbsRel $\downarrow$ & ($^\circ$) $\downarrow$ & ($^\circ$) $\downarrow$ & (cm) $\downarrow$ & relative $\downarrow$ & (cm) $\downarrow$ \\"], rows)
    rows = []
    for cohort, model, source in records:
        cells = []
        for metric in (POINT, ST):
            paired = source["contrasts"]["warm_vs_native"][metric]
            cells += [format_value(paired[key], metric) for key in ("mean_delta", "median_delta", "p95_delta")]
            cells += [f"{paired['relative_worsening_over_5_percent_count']}/{paired['relative_worsening_applicable_pairs']}"]
        rows.append([COHORT_LABELS[cohort], MODELS[model], *cells])
    tables["reliability.tex"] = _table(r"Paired-window deltas quantify typical gains and upper-tail worsening relative to native. Deltas are NativeRefine minus native: mean, median, and 95th percentile. Negative deltas indicate improvement; lower is better for every reported statistic. W counts windows worsening by more than 5\% over nonzero-reference pairs; all windows contribute to delta statistics. Shared-scale point deltas are relative and translation deltas are cm.",
        "reliability", "llrrrrrrrr", [r"Cohort & Model & \multicolumn{4}{c}{Shared-scale point delta (relative)} & \multicolumn{4}{c}{Shared-scale $T$ delta (cm)} \\",
        r" & & Mean $\downarrow$ & Median $\downarrow$ & p95 $\downarrow$ & W $\downarrow$ & Mean $\downarrow$ & Median $\downarrow$ & p95 $\downarrow$ & W $\downarrow$ \\"], rows)
    rows = []
    for cohort, model, source in records:
        if cohort.endswith("_dev"):
            continue
        times, count = source["timing_seconds"], source["windows"]
        live = cohort == "fresh_tum"
        keys = ("native_inference", "matching_inference") if live else ("native_cache_io", "matches_cache_io")
        rows.append([COHORT_LABELS[cohort], MODELS[model], "forward" if live else "cache",
                     *(format_value(times[key] / count, "seconds") for key in (*keys, "candidate_joint", "candidate_refit", "candidate_total"))])
    tables["runtime.tex"] = _table("Joint optimization accounts for most NativeRefine refinement time. Values are measured seconds per window across final-evaluation cases. Native and matcher columns report cache I/O in cache rows and live inference in forward rows. Joint/refit/total cover candidate optimization; times use window-weighted averages. Model initialization is recorded separately in whole-job time.",
        "runtime", "lllrrrrr", [r"Cohort & Model & Input mode & Native & Matcher & Joint & Refit & Total \\",
        r" & & & (s) $\downarrow$ & (s) $\downarrow$ & (s) $\downarrow$ & (s) $\downarrow$ & (s) $\downarrow$ \\"], rows)
    return tables, _handoff(records, ablations, final)


def _handoff(records, ablations, final):
    lines = ["# Final table handoff", "", "Complete approved ten-run final aggregate plus separate DEV evidence. Old CAL/TUM are previously observed; fresh TUM is separate. No metric-wise method choice is used.",
             "", "Tables multiply translation metres by 100 to show cm. Point/depth are relative; rotations are degrees. Displayed ties are all bold among the shown comparators. Numbers below retain Python float precision, before table rounding.",
             "", "## Exact cohort gains and counts", "",
             "| Cohort | Model | N/groups | Metric | Native | BA+refit | Ours | Gain vs native % | Gain vs BA % | >5% worsening vs native n/N | Ours fallbacks |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---|---:|"]
    wins = {(metric, reference): 0 for metric in (POINT, ST) for reference in ("native", "ba_native_refit")}
    for cohort, model, source in records:
        for metric in (POINT, ST):
            values = source["absolute_equal_group_means"]
            native, ba, ours = [values[method][metric] for method in PRIMARY]
            gains = [(baseline - ours) / baseline * 100 if baseline else None for baseline in (native, ba)]
            paired = source["contrasts"]["warm_vs_native"][metric]
            for reference in ("native", "ba_native_refit"):
                wins[(metric, reference)] += ours < values[reference][metric]
            lines.append(f"| {COHORT_LABELS[cohort]} | {MODELS[model]} | {source['windows']}/{source['groups']} | {metric} | {native!r} | {ba!r} | {ours!r} | {gains[0]!r} | {gains[1]!r} | {paired['relative_worsening_over_5_percent_count']}/{paired['relative_worsening_applicable_pairs']} | {source['fallback']['candidate_warm_transfer']['count']} |")
    lines += ["", "## Unrounded lower-error cohort counts", "", "These are descriptive counts across exposed and fresh cohorts, not twelve independent validation datasets."]
    for (metric, reference), count in wins.items():
        lines.append(f"- {metric}: Ours lower than {reference} in {count}/{len(records)} cohort-model cells; all other cells remain in the tables.")
    for reference in ("native", "ba_native_refit"):
        both = sum(all(source["absolute_equal_group_means"]["candidate_warm_transfer"][metric] < source["absolute_equal_group_means"][reference][metric]
                       for metric in (POINT, ST)) for _, _, source in records)
        exceptions = [f"{model}/{cohort}: {metric}" for cohort, model, source in records for metric in (POINT, ST)
                      if source["absolute_equal_group_means"]["candidate_warm_transfer"][metric] >= source["absolute_equal_group_means"][reference][metric]]
        lines.append(f"- Ours is lower on both primary metrics simultaneously than {reference} in {both}/{len(records)} cells.")
        lines.append(f"  Non-improvements: {', '.join(exceptions) if exceptions else 'none'}.")
    lines += ["", "## Ablation and runtime", "", "`ablation_2x2.tex` uses only the four fixed DEV cohorts. Its four arms are soft_joint, soft_transfer, centered_joint, centered_transfer; all are equal-group means.",
              "`runtime.tex` uses measured final preparation time divided by the full number of windows. Old rows are explicitly cache I/O, not model-forward measurements; fresh rows are live model/matcher forwards.",
              "Whole-job sums (seconds, including initialization/preparation/scoring; not parallel elapsed wall time):"]
    for key, source in final["cohorts"].items():
        lines.append(f"- {key}: N={source['windows']}; {source['timing_seconds']!r}")
    lines += ["", "## Input provenance", "", "- DEV_CONTROLS_AGGREGATE.json: four complete DEV cohorts, six reviewed dense comparisons.",
              "- FINAL_AGGREGATE.json: complete ten-job roster, eight equal-group cohort/model aggregates.",
              "- DEV_SO3_DIAGNOSTIC.json: uniform scoring-only rotation diagnostic; original rotations remain in appendix tables.",
              "- scale_transfer/runs/full_{backbone}_{domain}_s320_v1/per_case_scores.json: DEV joint and fixed 2x2 ablation.",
              "- Missing DEV joint SO(3) is shown as -- unless the diagnostic input explicitly supplies it; it is never copied from another arm.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-aggregate", type=Path, default=HERE / "DEV_CONTROLS_AGGREGATE.json")
    parser.add_argument("--final-aggregate", type=Path, default=HERE / "FINAL_AGGREGATE.json")
    parser.add_argument("--dev-so3", type=Path, default=HERE / "DEV_SO3_DIAGNOSTIC.json")
    parser.add_argument("--scale-runs", type=Path, default=HERE.parent / "scale_transfer/runs")
    parser.add_argument("--output-dir", type=Path, default=HERE / "manuscript_updates/tables")
    parser.add_argument("--handoff", type=Path, default=HERE / "TABLE_HANDOFF.md")
    args = parser.parse_args(argv)
    if not args.final_aggregate.is_file():
        print(json.dumps({"status": "pending", "reason": "complete FINAL_AGGREGATE.json not available"}))
        return 2
    dev, final, rotation = [dev_helper._read(path) for path in (args.dev_aggregate, args.final_aggregate, args.dev_so3)]
    scale_cases = {f"{model}/{domain}": dev_helper._read(args.scale_runs / f"full_{model}_{domain}_s320_v1/per_case_scores.json")["cases"]
                   for model in MODELS for domain in ("nusc", "tart")}
    tables, handoff = build_tables(dev, final, rotation, scale_cases)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.handoff.parent.mkdir(parents=True, exist_ok=True)
    for filename, contents in tables.items():
        (args.output_dir / filename).write_text(contents, encoding="utf-8")
    args.handoff.write_text(handoff, encoding="utf-8")
    print(json.dumps({"status": "complete", "tables": len(tables), "handoff": str(args.handoff)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
