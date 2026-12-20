"""Seven-arm locked evaluation from caller-supplied native/match/BA caches only."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backbone", choices=("map", "pi3x"), required=True)
    parser.add_argument("--roles", choices=("CAL", "TEST_NEW"), nargs="+", required=True)
    parser.add_argument("--native-cache-dir", type=Path, required=True)
    parser.add_argument("--matches-dir", type=Path, required=True)
    parser.add_argument("--ba-predictions-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    import final_evaluation_runner as runner
    runner.run_final(runner.paper._read_manifest(args.manifest), root=args.root,
        output_dir=args.output_dir, backbone=args.backbone, roles=args.roles,
        lock_path=ROOT / "evidence/FINAL_METHOD_LOCK.json", device=args.device,
        native_cache_dir=args.native_cache_dir, matches_dir=args.matches_dir,
        ba_predictions_dir=args.ba_predictions_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
