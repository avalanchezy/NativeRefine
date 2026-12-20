"""Regression tests for paper aggregation, using the frozen local experiment."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
MODULE = None


class PaperEvidenceTests(unittest.TestCase):
    def setUp(self):
        global MODULE
        path = HERE / "build_tables.py"
        self.assertTrue(path.exists(), "The R3 evidence generator has not been implemented")
        if MODULE is None:
            spec = importlib.util.spec_from_file_location("r3_paper_tables", path)
            MODULE = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(MODULE)
        self.generator = MODULE

    def evidence(self):
        if (PROJECT / "revision_r3/local_runs/v1").is_dir():
            return self.generator.build_evidence(PROJECT)
        return json.loads((HERE / "evidence.json").read_text(encoding="utf-8"))

    def test_physical_groups_not_windows_determine_metric_weight(self):
        # Pooling windows would yield 0.4 instead of the correct 0.3.
        groups = [{"native": {"point": 0.1}}, {"native": {"point": 0.5}}]
        self.assertAlmostEqual(self.generator.mean_groups(groups)["native"]["point"], 0.3)

    def test_native_cold_call_is_not_included_in_warm_mean(self):
        rows = [
            {"native_forward_seconds": 60.0, "first_forward_includes_model_load": True,
             "peak_allocated_mib": 1000},
            {"native_forward_seconds": 1.0, "first_forward_includes_model_load": False,
             "peak_allocated_mib": 1100},
            {"native_forward_seconds": 3.0, "first_forward_includes_model_load": False,
             "peak_allocated_mib": 1050},
        ]
        stats = self.generator.native_stats(rows)
        self.assertEqual(stats["cold_seconds"], 60.0)
        self.assertEqual(stats["warm_mean_seconds"], 2.0)
        self.assertEqual(stats["warm_windows"], 2)
        self.assertEqual(stats["peak_allocated_mib"], 1100)

    def test_live_cohorts_preserve_all_windows_and_equal_recording_fresh_tum(self):
        if not (PROJECT / "revision_r3/local_runs/v1").is_dir():
            self.skipTest("Optional full-local integration: raw local_runs are not bundled")
        evidence = self.generator.build_evidence(PROJECT)
        self.assertEqual(evidence["coverage"]["windows_per_backbone"], {"vggt": 600, "da3": 600})
        self.assertEqual(len(evidence["cohorts"]), 12)
        rows = {(row["backbone"], row["cohort"]): row for row in evidence["cohorts"]}
        fresh = rows["vggt", "TUM fresh"]
        self.assertEqual((fresh["windows"], fresh["groups"]), (92, 2))
        self.assertAlmostEqual(fresh["metrics"]["native_refine"]["shared_scale_point_relative_error"],
                               0.165944640466169, places=12)
        self.assertAlmostEqual(fresh["metrics"]["native_refine"]["shared_scale_translation_m"],
                               0.06480255235223112, places=12)
        dev = rows["vggt", "nuScenes DEV"]
        self.assertEqual((dev["windows"], dev["groups"]), (18, 6))
        self.assertAlmostEqual(dev["metrics"]["native_refine"]["shared_scale_point_relative_error"],
                               0.10474573901307388, places=12)

    def test_strict_improvement_counts_retain_mixed_results(self):
        counts = self.evidence()["improvement_counts"]
        self.assertEqual(counts["native"], {"point": 9, "translation": 3, "both": 3, "cells": 12})
        self.assertEqual(counts["ba_refit"], {"point": 10, "translation": 6, "both": 5, "cells": 12})
        self.assertEqual(counts["no_nuisance_refit"], {"point": 7, "translation": 7, "both": 5, "cells": 12})

    def test_stage_costs_use_live_staging_not_evaluation_cache_loads(self):
        evidence = self.evidence()
        runtime = {row["job"]: row for row in evidence["runtime"]}
        nusc = runtime["vggt_nusc33"]
        self.assertAlmostEqual(nusc["native"]["cold_seconds"], 58.816348800086416)
        self.assertAlmostEqual(nusc["native"]["warm_mean_seconds"], 0.770, places=3)
        self.assertAlmostEqual(nusc["matching"]["mean_seconds"], 3.993, places=3)
        self.assertAlmostEqual(nusc["refinement"]["mean_seconds"], 10.172, places=3)
        self.assertEqual(nusc["refinement"]["steps_completed"], {"400": 33})
        self.assertIsNone(nusc["refinement"]["peak_allocated_mib"])
        self.assertEqual(runtime["da3_nusc33"]["matching"]["source"], nusc["matching"]["source"])
        self.assertTrue(runtime["da3_nusc33"]["matching"]["reused"])

    def test_native_preparation_diagnostics_label_cache_io_explicitly(self):
        for job in self.evidence()["jobs"]:
            self.assertEqual(job["diagnostics"]["native"].get("runtime_kind"), "cache_load")

    def test_paper_evidence_and_emitted_tables_are_portable(self):
        evidence = self.evidence()
        serialized = json.dumps(evidence)
        self.assertNotIn("C:", serialized)
        self.assertNotIn("Users", serialized)
        self.assertNotIn('"case_id"', serialized)
        self.assertNotIn('"group_id"', serialized)
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            out = Path(temporary)
            self.generator.emit(evidence, out / "evidence", out / "tables")
            main = (out / "tables" / "main_predicted_k.tex").read_text(encoding="utf-8")
            self.assertEqual(main.count("VGGT &") + main.count("DA3 &"), 12)
            self.assertIn("46.88", main)  # Translation in cm, not meters.
            for backbone in ("vggt", "da3"):
                table = (out / "tables" / f"appendix_predicted_k_{backbone}.tex").read_text(encoding="utf-8")
                self.assertEqual(table.count("NativeRefine &"), 6)
                self.assertEqual(table.count("No nuisance + refit &"), 6)
            emitted = json.loads((out / "evidence" / "evidence.json").read_text(encoding="utf-8"))
            self.assertEqual(emitted, evidence)

    def test_portable_cli_rebuilds_tables_without_raw_runs(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temporary:
            out = Path(temporary)
            result = subprocess.run([
                sys.executable, str(HERE / "build_tables.py"),
                "--evidence", str(HERE / "evidence.json"),
                "--output-dir", str(out / "rebuilt"),
                "--project", str(out / "no_raw_runs"),
            ], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(list((out / "rebuilt/tables").glob("*.tex"))), 4)
            original = json.loads((HERE / "evidence.json").read_text(encoding="utf-8"))
            rebuilt = json.loads((out / "rebuilt/evidence.json").read_text(encoding="utf-8"))
            self.assertEqual(rebuilt, original)


if __name__ == "__main__":
    unittest.main()
