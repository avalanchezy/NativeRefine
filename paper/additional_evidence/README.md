# Evidence for Section 4 and Appendices J to O

This folder holds the scalar results behind the mechanism controls and external comparisons in Section 4 and Appendices J to M, the additional baselines with matched inputs in Appendix N, and the sensitivity to the fixed constants in Appendix O. It contains no model weights, predictions, or dataset files.

## Rebuilding the tables

```text
node exact_group_bootstrap.js   # writes exact_ci.json
node build_tables.js            # writes generated_tables/*.tex
node build_matched_tables.js    # writes generated_tables/matched_*.tex (Appendix N, Tables 32-35)
node build_sensitivity_table.js # writes generated_tables/sensitivity.tex (Appendix O, Table 36)
```

The scripts use only Node.js, this folder, and the evidence in the parent folder.

## Files

| File | Contents |
|---|---|
| nondev_replay_summary.json | Non-DEV mechanism replay: cell means, group means, and tail counts |
| nondev_replay_windows.json | The same replay per window: P, ST, R, SA-T, and depth-motion scale gap for six outputs |
| allview_windows.json | All-view nuScenes P and ST per window |
| exact_ci.json | Exhaustively enumerated paired group-bootstrap intervals |
| same_camera_diagnostics.json | Same-camera checks on the 548 DEV replays |
| official_comparison.json | Paired comparison with MASt3R-SfM and official VGGT+BA |
| external_tables.json | MASt3R-SfM, VGGT+BA, fixed-K COLMAP, and 7-Scenes result tables |
| appendix_n_evidence.json | Appendix N: official releases and commits, same-initialization means, and RGB-only system means with coverage |
| sensitivity_windows.json | Appendix O: P, ST, R, and SA-T per fresh TUM window for the frozen configuration and ten perturbed settings |
| bound_usage.json | Appendix O: bound usage of the saved NativeRefine state of each of the 1200 Known-K replays |

Fresh TUM cells in the non-DEV replay use regenerated FP32 native predictions, labelled REGENERATED_FP32_MATH_SOURCE.

In appendix_n_evidence.json, each mean is taken over the windows where the method returned a complete output, with equal physical-group weights, and the NativeRefine rows of the same cell use the same windows. build_matched_tables.js also checks the counts quoted in the Appendix N text.

Each setting in sensitivity_windows.json changes one group of constants of the frozen configuration and reuses the native predictions, matches, and seed of the non-DEV replay. The constants are the literals in `code/bounds_refinement.py` (depth bound), `code/scale_transfer_refinement.py` (ray bound, regularization weights, refit steps), and `code/correspondence_probe.py` (camera bounds); the joint step count is a run argument. build_sensitivity_table.js also checks the numbers quoted in the Appendix O text and that the frozen configuration reproduces nondev_replay_windows.json on all 184 windows.
