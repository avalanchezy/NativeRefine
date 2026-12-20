# Known-K scalar evidence

This folder reproduces one appendix table from completed, frozen DEV results. It does not run models, refinement, or scoring.

- `knownk_results.json` retains all equal-group metrics, diagnostics, paired comparisons, and window/group identifiers from the completed four-cell result summary. Only four private absolute `source` paths were removed. No scalar values or window identifiers were changed.
- `generate_table.py` is a standalone Python standard-library generator. It has no workspace imports or default workspace paths.
- `test_generate_table.py` checks row/block ordering, metric units, actual minima, rounded ties, complete paired rosters, and generation after copying the generator and evidence outside the workspace.

The four cells contain six methods each: native, centered joint, no-nuisance joint, no-nuisance + refit, direct emission, and NativeRefine. Each backbone uses the same 18 nuScenes and 256 TartanAir DEV windows: 548 paired backbone-window replays on 274 DEV inputs. Reported metrics are equal-group means within each cell. Smaller is better. Four decimal places are used throughout; all ties at displayed precision are bolded, irrespective of method.

Direct emission and joint-only controls use 320 steps. NativeRefine and no-nuisance + refit use 320 + 80. Successful centered/refit/emission arms share Stage 1 cameras; shared-scale translation can change through depth-dependent scale. Retained fallback diagnostics are interpreted separately.

## Replay protocol

MapAnything/TartanAir uses recovered native predictions. MapAnything/nuScenes and both Pi3X cells use fresh local native predictions. Within every cell, all six arms share the same native geometry, saved RGB-match cache, and known calibration; the arms were evaluated together.

- MapAnything source: `3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9`; checkpoint: `a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa`.
- Pi3X source: `9fa3ddb3f8d53041f8b2738df404f62223bbaa7b`. The existing local checkpoint's historical immutable revision was not retained.
- Runtime: PyTorch `2.8.0+cu128`. MapAnything uses FP32 with TF32 enabled. Pi3X uses FP32 weights with bf16 autocast and TF32 disabled.
- Windows Pi3X uses an explicit `CUDNN_ATTENTION + MATH` policy for Flash-only attention requests and the upstream PyTorch RoPE implementation.

MapAnything native inference receives RGB and known calibration; Pi3X native inference receives RGB only. Refinement uses known calibration for both backbones.

## Reproduce

Copy this folder anywhere with Python 3.10 or newer, then run:

```text
python generate_table.py --evidence knownk_results.json --output-dir generated
python -m unittest -v
```

The generated `knownk_mechanisms.tex` uses `booktabs`, fits a six-column `tabular*` to the surrounding `linewidth`, and has label `tab:knownk-mechanisms`. Table rendering/layout should be checked in the containing manuscript.

Scope: scalar table reproduction from the supplied evidence. Raw images, model weights, and native geometry caches are outside this artifact.
