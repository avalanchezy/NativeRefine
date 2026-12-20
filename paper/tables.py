"""Regenerate all thirteen manuscript tables from the supplied scalar evidence."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "tables")
    args = parser.parse_args(argv)
    import build_final_tables
    evidence = ROOT / "evidence"
    status = build_final_tables.main([
        "--dev-aggregate", str(evidence / "DEV_CONTROLS_AGGREGATE.json"),
        "--final-aggregate", str(evidence / "FINAL_AGGREGATE.json"),
        "--dev-so3", str(evidence / "DEV_SO3_DIAGNOSTIC.json"),
        "--scale-runs", str(evidence / "scale_runs"), "--output-dir", str(args.output_dir),
        "--handoff", str(args.output_dir / "TABLE_HANDOFF.md")])
    import build_epo_historical
    historical = json.loads((evidence / "EPO_HISTORICAL_AGGREGATE.json").read_text(encoding="utf-8"))
    (args.output_dir / "epo_historical.tex").write_text(build_epo_historical.render_tex(historical), encoding="utf-8")
    print(json.dumps({"status": "complete", "tables": 13, "historical_camera_cells": len(historical["cohorts"])}))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
