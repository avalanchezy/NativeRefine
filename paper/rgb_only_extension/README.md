# RGB-only / Predicted-K extension: results and table reproduction

This folder contains full-precision scalar evidence for 1,200 completed
VGGT/DA3 model-window evaluations (600 frozen windows per backbone, ten jobs),
the table generator, and its portable regression tests. It reproduces all four
new manuscript tables, including matched no-nuisance results and measured
local stage costs. Known-K R2 evidence/code remain separate in the parent.

Python 3.10+ and its standard library suffice. From this folder:

```text
python build_tables.py --evidence evidence.json --output-dir regenerated
python -m unittest discover -s . -p test_build_tables.py -v
```

Tables appear in regenerated/tables/; evidence.json and EVIDENCE.md are also
written under regenerated/. The optional original-checkout integration test
is skipped when the original local run files are absent. Project-relative
source references in the evidence are provenance labels, not bundled files.
Running build_tables.py without --evidence is an original-checkout audit mode
and requires the unbundled local run artifacts.

Scope: results/table reproduction, NOT a standalone four-backbone inference
or Predicted-K solver bundle. Scalar evidence cannot independently recompute
the underlying 1,200 real-data scores. Real reruns additionally need licensed
benchmark data, prepared windows and rosters, official VGGT/DA3 source and
weights, RGB matcher inputs/implementation, a compatible BA solver, and the
complete extension evaluation pipeline. These assets and raw dense predictions
are not included. The R2 Known-K cached-input entry point is not a substitute
for the Predicted-K evaluation pipeline or its separate target intrinsics.

The evidence retains all reported cells and mixed results. Inference uses
fixed native predicted K; target K is used only for scoring. Fresh TUM is
equal-recording weighted. Timings are observed stages on one RTX 5070 Ti,
not repeated end-to-end latency or a cross-GPU speed comparison; refiner peak
memory was not recorded. Table generation and tests add no scientific evidence.
