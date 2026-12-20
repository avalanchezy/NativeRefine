"""Rebuild the historical camera-only appendix from full-precision case JSON."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("native", "ba_prior", "epo", "ours")
EXPECTED = {("nusc", "dev"): (18, 6), ("nusc", "cal"): (15, 4),
            ("tart", "dev"): (256, 1), ("tart", "cal"): (64, 2),
            ("tum", "test_new"): (155, 3)}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def index(rows, key, role):
    selected = [row for row in rows if row["role"] == role]
    result = {row[key]: row for row in selected}
    if len(result) != len(selected):
        raise ValueError("duplicate historical case ID")
    return result


def match_cohort(current, historical, ba, epo, *, role, expected):
    current = index(current, "case_id", role)
    historical = index(historical, "case_id", role)
    ba, epo = index(ba, "id", role), index(epo, "id", role)
    if any(set(source) != set(current) for source in (historical, ba, epo)):
        raise ValueError("historical/current case IDs differ; no subset comparison")
    groups = sorted({row["group_id"] for row in current.values()})
    if (len(current), len(groups)) != expected:
        raise ValueError("historical cohort window/group counts differ")
    values = {method: {group: [] for group in groups} for method in METHODS}
    for case_id, row in current.items():
        group = row["group_id"]
        if historical[case_id]["group_id"] != group or any(source[case_id]["group"] != group for source in (ba, epo)):
            raise ValueError(f"historical group mismatch: {case_id}")
        if row["scores"]["native"] != historical[case_id]["scores"]["native"]:
            raise ValueError(f"historical native score mismatch: {case_id}")
        requested = row["scores"]["native"]["raw"]["coverage"]["pose_requested"]
        for method in METHODS:
            if method in ("native", "ours"):
                scores = row["scores"]["native" if method == "native" else "candidate_warm_transfer"]
                rotation = scores["raw"]["pose_rotation_deg"]
                translation = scores["one_window_aligned"]["pose_scale_aligned_translation_m"]
                coverage = scores["raw"]["coverage"]
            else:
                source = (ba if method == "ba_prior" else epo)[case_id]
                if source["status"] != "complete":
                    raise ValueError(f"incomplete {method} case {case_id}: {source.get('reason')}")
                scores = source["scores"]
                rotation, translation = scores["pose_rotation_deg"], scores["pose_scale_aligned_translation_m"]
                coverage = scores["pose_coverage"]
            if requested <= 0 or coverage["pose_requested"] != requested or coverage["pose_scored"] != requested:
                raise ValueError(f"partial camera support: {case_id}/{method}")
            if not np.isfinite([rotation, translation]).all():
                raise ValueError(f"nonfinite camera score: {case_id}/{method}")
            values[method][group].append([rotation, translation])
    means = {method: dict(zip(("rotation_deg", "sat_m"),
             np.mean([np.mean(rows, axis=0) for rows in grouped.values()], axis=0).tolist()))
             for method, grouped in values.items()}
    return {"windows": len(current), "groups": len(groups), "case_ids": sorted(current),
            "group_ids": groups, "role": role, "means": means,
            "native_source_scores_exact": True, "all_method_ids_groups_support_exact": True,
            "ba_failed_cases": 0, "epo_failed_cases": 0,
            "ours_fallback_cases": sum(row["arms"]["candidate_warm_transfer"]["fallback"] for row in current.values()),
            "epo_iteration_range": [min(row["completed_iterations"] for row in epo.values()),
                                    max(row["completed_iterations"] for row in epo.values())]}


def build_evidence(paper_root, final_root):
    paper, final = Path(paper_root), Path(final_root)
    registry = read(paper / "analysis/generated/summary.json")["runs"]
    ba_registry = read(paper / "revision_r1/results/ba_prior_summary.json")["cohorts"]
    final_paths = read(final / "FINAL_RUN_PATHS.json")
    cohorts = {}
    for (domain, split), expected in EXPECTED.items():
        for backbone in ("map", "pi3x"):
            key = f"{domain}_{backbone}_{split}"
            role = split.upper()
            if split == "dev":
                current_path = final / f"runs/full_{backbone}_{domain}_v1/per_case_scores.json"
            else:
                final_key = f"{backbone}_{domain}_cal" if split == "cal" else f"{backbone}_tum_observed"
                current_path = final / final_paths[final_key] / "per_case_scores.json"
            historical, ba, epo, source_paths, configs, commits = [], [], [], [], [], []
            # Registry selects audited attempts only; values always come from case rows.
            for source in registry[key]["source_paths"]:
                path = paper / "results/runs" / source.replace("\\", "/").split("/")[-1] / "per_case_scores.json"
                historical.extend(read(path)["cases"])
                source_paths.append(str(path.resolve()))
            for source in ba_registry[key]["source_paths"]:
                run = source.replace("\\", "/").split("/")[-2]
                path = paper / "revision_r1/runs" / run / "report.json"
                document = read(path)
                if document["status"] != "complete":
                    raise ValueError(f"incomplete BA report: {path}")
                ba.extend(document["rows"])
                source_paths.append(str(path.resolve()))
            for source in registry[f"epo_{backbone}_{domain}_{split}"]["source_paths"]:
                path = paper / "results/runs" / source.replace("\\", "/").split("/")[-1] / "report.json"
                document = read(path)
                if document["status"] != "complete":
                    raise ValueError(f"incomplete EPO report: {path}")
                epo.extend(document["rows"])
                configs.append(document["configuration"])
                commits.append(document["epo_commit"])
                source_paths.append(str(path.resolve()))
            current = read(current_path)["cases"]
            cohort = match_cohort(current, historical, ba, epo, role=role, expected=expected)
            cohort.update(domain=domain, backbone=backbone, split=split, sources=[str(current_path.resolve()), *source_paths],
                          epo_configuration=configs, epo_commits=sorted(set(commits)))
            cohorts[key] = cohort
    return {"status": "complete", "cohorts": cohorts, "methods": list(METHODS)}


def render_tex(document):
    lines = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}",
        r"\caption{NativeRefine achieves lower camera errors than official EPO in all ten previously evaluated cohort--model cells. Each cell is original acos rotation (degrees) / independently scale-aligned (SA) translation (cm). The camera-only comparison shares native inputs and complete coverage; EPO uses edge alignment, focal/depth optimization and a variable iteration budget. Matched dense-refit results and the uniform SO(3) diagnostic appear in Tables~\ref{tab:main-reconstruction} and~\ref{tab:main-cameras}.}",
        r"\label{tab:epo-historical}", r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
        r" & & & \multicolumn{4}{c}{Original $R$ ($^\circ$) $\downarrow$ / SA $T$ (cm) $\downarrow$} \\",
        r"Observed cohort & Model & $N/G$ & Native & BA-prior & EPO & Ours \\", r"\midrule"]
    for cohort in document["cohorts"].values():
        domain = {"nusc": "nuScenes", "tart": "TartanAir", "tum": "TUM"}[cohort["domain"]]
        split = "observed" if cohort["split"] == "test_new" else cohort["split"].upper()
        model = "Map" if cohort["backbone"] == "map" else r"$\pi^3$X"
        cells = [f"{domain} {split}", model, f"{cohort['windows']}/{cohort['groups']}"]
        cells += [f"{cohort['means'][m]['rotation_deg']:.3f} / {100 * cohort['means'][m]['sat_m']:.3f}" for m in METHODS]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def render_handoff(document):
    lines = ["# Historical EPO appendix handoff", "",
        "Full-precision case JSON only; no rounded TeX values were reused. Ten observed cohort-model cells, 1016 model-window evaluations / 508 unique historical inputs. Fresh TUM is excluded.", "",
        "Every cohort has exact shared current/historical native, BA-prior and EPO IDs, roles and groups, complete camera support, and identical historical/current native score dictionaries. No favorable subset intersection is used. Historical BA/EPO failures are zero; current R2 fallback counts are retained below.", "",
        "Metrics: original acos rotation in degrees and independently scale-aligned translation in metres below (the TeX multiplies translation by 100 to display cm). Means weight physical groups equally. Do not mix this original diagnostic with SO(3)-projected rotation or infer matched dense-reconstruction superiority. EPO's official edge objective, optimized focal/depth and variable pose-early-stop budget differ from fixed-K R2 320+80. The table has no winner bolding.", "",
        "| Cohort | N/G | Method | Original acos R deg | SA T m |", "|---|---:|---|---:|---:|"]
    for key, cohort in document["cohorts"].items():
        for method, values in cohort["means"].items():
            lines.append(f"| {key} | {cohort['windows']}/{cohort['groups']} | {method} | {values['rotation_deg']!r} | {values['sat_m']!r} |")
    lines += ["", "## Provenance and coverage", ""]
    for key, cohort in document["cohorts"].items():
        lines += [f"### {key}", "", f"Exact IDs/groups/support: PASS; native source scores: exact. BA/EPO failures: 0/0; R2 fallbacks: {cohort['ours_fallback_cases']}. EPO completed iterations: {cohort['epo_iteration_range']}; source commit(s): {', '.join(cohort['epo_commits'])}.", ""]
        lines += [f"- `{source}`" for source in cohort["sources"]]
        lines += ["", "EPO saved configuration: `" + json.dumps(cohort["epo_configuration"], sort_keys=True) + "`", ""]
    lines += ["## Reproduction", "", "From final_validation:", "", "```text",
              "python build_epo_historical.py", "python -m pytest -p no:cacheprovider -o addopts='' tests/test_build_epo_historical.py -q", "```", "",
              "Tests cover hand-derived unequal-group means; ID/group/native-score/coverage/failure rejection; and actual ten-cohort source integration plus artifact writing. No scientific run or current manuscript edit is performed.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-root", type=Path, default=HERE.parents[1])
    parser.add_argument("--final-root", type=Path, default=HERE)
    parser.add_argument("--table", type=Path, default=HERE / "manuscript_updates/tables/epo_historical.tex")
    parser.add_argument("--handoff", type=Path, default=HERE / "EPO_HANDOFF.md")
    args = parser.parse_args(argv)
    evidence = build_evidence(args.paper_root, args.final_root)
    for path, content in ((args.table, render_tex(evidence)), (args.handoff, render_handoff(evidence))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    print(json.dumps({"status": "complete", "cohorts": len(evidence["cohorts"]),
                      "model_windows": sum(c["windows"] for c in evidence["cohorts"].values())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
