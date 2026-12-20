# Paper code, evidence, and tables

This folder holds the supplementary material of the paper: the original experiment code,
the saved scores behind the reported results, and the scripts that turn those scores into
the LaTeX tables. To use the method, start from the package in
the repository root. [`tests/test_paper_parity.py`](../tests/test_paper_parity.py) checks that
the package returns exactly the same geometry as the code here.

## Rebuild the tables

Python 3.10+, no GPU, and no model weights. Run from this folder:

```bash
python tables.py --output-dir out/known_k
python rgb_only_extension/build_tables.py --evidence rgb_only_extension/evidence.json --output-dir out/predicted_k
python knownk_mechanisms/generate_table.py --evidence knownk_mechanisms/knownk_results.json --output-dir out/mechanisms
```

The tables for Section 4 and Appendices J to O use Node.js only:

```bash
cd additional_evidence
node exact_group_bootstrap.js
node build_tables.js
node build_matched_tables.js
node build_sensitivity_table.js
```

## Contents

| Folder | Contents |
|---|---|
| `code/` | Experiment code for the Known-K study: refiner, ablations, controls, scoring, and aggregation |
| `evidence/` | Known-K scores (MapAnything and Pi3X, 1,200 model-window evaluations) |
| `rgb_only_extension/` | Predicted-K scores (VGGT and DA3, 1,200 evaluations) with their table generator and tests |
| `knownk_mechanisms/` | Mechanism controls on 548 development replays, with their table generator and tests |
| `additional_evidence/` | Mechanism controls on the other 652 replays, all-view and external comparisons, additional baselines, and sensitivity |
| `tables/` | The generated Known-K tables |

## Replay the seven-output Known-K comparison

`reproduce_cached.py` runs all seven outputs of the main comparison, including BA + refit, from
saved native predictions, matches, and bundle-adjusted cameras. `smoke_test.py` runs the same
path on a small synthetic window and shows the expected file formats:

```bash
python smoke_test.py --output-dir out/smoke
python reproduce_cached.py --manifest inputs/manifest.json --root inputs \
  --native-cache-dir inputs/native --matches-dir inputs/matches --ba-predictions-dir inputs/ba \
  --backbone map --roles CAL --output-dir out/cached --device cpu
```

`manifest.json` holds `{"rows": [...]}`. Each row has `id`, `role` (`CAL` or `TEST_NEW`), `group`
(the physical scene or recording), `dataset`, and `npz`, the path of the window file.

| File | Arrays |
|---|---|
| window `npz` | `images` `[V,3,H,W]` (uint8, or float in [0, 1]), `intrinsics` `[V,3,3]`; for scoring only: `depth_z` `[V,H,W]`, `valid` `[V,H,W]`, `c2w` `[V,4,4]` |
| `native/ID.npz` | `depth_z` `[1,V,H,W]`, `c2w` `[1,V,4,4]` |
| `matches/ID.npz` | the fields of `nativerefine.Matches` |
| `ba/ID.npz` | `c2w` `[1,V,4,4]`, and optionally `metadata_json` with `source_status` and `source_reason` |

H and W are multiples of 14, depth is measured along the optical axis, and translation is in metres.
Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` for deterministic CUDA runs.

Datasets, dense predictions, and model weights are not included, so the scores themselves cannot be
recomputed from this folder alone.
