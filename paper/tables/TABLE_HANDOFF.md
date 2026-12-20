# Final table handoff

Complete approved ten-run final aggregate plus separate DEV evidence. Old CAL/TUM are previously observed; fresh TUM is separate. No metric-wise method choice is used.

Tables multiply translation metres by 100 to show cm. Point/depth are relative; rotations are degrees. Displayed ties are all bold among the shown comparators. Numbers below retain Python float precision, before table rounding.

## Exact cohort gains and counts

| Cohort | Model | N/groups | Metric | Native | BA+refit | Ours | Gain vs native % | Gain vs BA % | >5% worsening vs native n/N | Ours fallbacks |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|
| nuScenes DEV | MapAnything | 18/6 | shared_scale_point_relative_error | 0.09029571913308376 | 0.08732030180181895 | 0.08762195900325542 | 2.96111505118817 | -0.3454605575243118 | 1/18 | 0 |
| nuScenes DEV | MapAnything | 18/6 | shared_scale_translation_m | 0.5309718416528871 | 0.4133121993372441 | 0.44760344467642516 | 15.701095695948883 | -8.296693248872854 | 0/18 | 0 |
| nuScenes DEV | Pi3X | 18/6 | shared_scale_point_relative_error | 0.062345553587145275 | 0.06059827857951411 | 0.06082534313777627 | 2.4383622598588217 | -0.37470463449587055 | 1/18 | 0 |
| nuScenes DEV | Pi3X | 18/6 | shared_scale_translation_m | 0.3581295867342725 | 0.2831063640204222 | 0.306273233094796 | 14.479773679786263 | -8.183097244928975 | 0/18 | 0 |
| TartanAir DEV | MapAnything | 256/1 | shared_scale_point_relative_error | 0.2760508534862426 | 0.2738070520194202 | 0.2721473546335291 | 1.4140506371982644 | 0.6061558216452877 | 0/256 | 0 |
| TartanAir DEV | MapAnything | 256/1 | shared_scale_translation_m | 0.05590295379407076 | 0.03405345338572166 | 0.019196850680241972 | 65.66040007303147 | 43.6273012818986 | 0/256 | 0 |
| TartanAir DEV | Pi3X | 256/1 | shared_scale_point_relative_error | 0.17503584899706684 | 0.17496719847789438 | 0.1737323034521011 | 0.7447306094350836 | 0.7057865911645654 | 1/256 | 0 |
| TartanAir DEV | Pi3X | 256/1 | shared_scale_translation_m | 0.02552751721035899 | 0.01853767631452133 | 0.013974490489090947 | 45.25714986720236 | 24.615737959864198 | 33/256 | 0 |
| nuScenes CAL | MapAnything | 15/4 | shared_scale_point_relative_error | 0.16682553518606041 | 0.16601145564748856 | 0.1657465583398672 | 0.6467695997437238 | 0.15956567972263688 | 0/15 | 0 |
| nuScenes CAL | MapAnything | 15/4 | shared_scale_translation_m | 0.28731316818783514 | 0.308267824347854 | 0.2696306721671828 | 6.154432855333722 | 12.533631189829423 | 4/15 | 0 |
| nuScenes CAL | Pi3X | 15/4 | shared_scale_point_relative_error | 0.08981548547977089 | 0.08998849939665764 | 0.08982409706107969 | -0.00958808078896143 | 0.18269260703335455 | 1/15 | 0 |
| nuScenes CAL | Pi3X | 15/4 | shared_scale_translation_m | 0.17191414007010097 | 0.20131982531461992 | 0.1585462528024578 | 7.775909103342047 | 21.246577402556436 | 5/15 | 0 |
| TartanAir CAL | MapAnything | 64/2 | shared_scale_point_relative_error | 0.17909810786702304 | 0.17733989599969519 | 0.17423772316499037 | 2.7138113070638474 | 1.749280846939344 | 0/64 | 0 |
| TartanAir CAL | MapAnything | 64/2 | shared_scale_translation_m | 0.08535024951669554 | 0.05811437396248613 | 0.03267960357066349 | 61.71117980824301 | 43.766745914257356 | 1/64 | 0 |
| TartanAir CAL | Pi3X | 64/2 | shared_scale_point_relative_error | 0.07066367848261262 | 0.07064055499951569 | 0.0700155351808456 | 0.9172227029286325 | 0.8847889412453877 | 3/64 | 0 |
| TartanAir CAL | Pi3X | 64/2 | shared_scale_translation_m | 0.031185797744886907 | 0.027842149850917854 | 0.027788842844503944 | 10.892634295173398 | 0.19146153116531947 | 9/64 | 0 |
| TUM observed | MapAnything | 155/3 | shared_scale_point_relative_error | 0.04447944227601619 | 0.04784156702033649 | 0.04326089636673252 | 2.739571017374748 | 9.574666840776391 | 4/155 | 0 |
| TUM observed | MapAnything | 155/3 | shared_scale_translation_m | 0.019069839574616745 | 0.015835335546054857 | 0.013413818441830086 | 29.659510824177087 | 15.29185849698055 | 12/155 | 0 |
| TUM observed | Pi3X | 155/3 | shared_scale_point_relative_error | 0.028921711291769334 | 0.031535194011070765 | 0.028804884906234923 | 0.40394008624122235 | 8.657974654848603 | 14/155 | 0 |
| TUM observed | Pi3X | 155/3 | shared_scale_translation_m | 0.007719782051931456 | 0.008771883518192192 | 0.008018959635082654 | -3.8754667053889795 | 8.583377578464571 | 71/155 | 0 |
| TUM fresh | MapAnything | 92/2 | shared_scale_point_relative_error | 0.13280522010687493 | 0.14019570669060177 | 0.13139343988551222 | 1.063045729849006 | 6.278556606954659 | 11/92 | 0 |
| TUM fresh | MapAnything | 92/2 | shared_scale_translation_m | 0.047717334757320796 | 0.03590135525937392 | 0.03454412309763824 | 27.60676330033609 | 3.7804482642234074 | 7/92 | 0 |
| TUM fresh | Pi3X | 92/2 | shared_scale_point_relative_error | 0.06802990564977202 | 0.07146185102723006 | 0.06672436052463142 | 1.9190753135271659 | 6.629397971784207 | 6/92 | 0 |
| TUM fresh | Pi3X | 92/2 | shared_scale_translation_m | 0.03051366409472142 | 0.02809381188301338 | 0.022295164262793994 | 26.93383464671865 | 20.64030201514048 | 32/92 | 0 |

## Unrounded lower-error cohort counts

These are descriptive counts across exposed and fresh cohorts, not twelve independent validation datasets.
- shared_scale_point_relative_error: Ours lower than native in 11/12 cohort-model cells; all other cells remain in the tables.
- shared_scale_point_relative_error: Ours lower than ba_native_refit in 10/12 cohort-model cells; all other cells remain in the tables.
- shared_scale_translation_m: Ours lower than native in 11/12 cohort-model cells; all other cells remain in the tables.
- shared_scale_translation_m: Ours lower than ba_native_refit in 10/12 cohort-model cells; all other cells remain in the tables.
- Ours is lower on both primary metrics simultaneously than native in 10/12 cells.
  Non-improvements: pi3x/nusc_cal: shared_scale_point_relative_error, pi3x/tum_observed: shared_scale_translation_m.
- Ours is lower on both primary metrics simultaneously than ba_native_refit in 10/12 cells.
  Non-improvements: map/nusc_dev: shared_scale_point_relative_error, map/nusc_dev: shared_scale_translation_m, pi3x/nusc_dev: shared_scale_point_relative_error, pi3x/nusc_dev: shared_scale_translation_m.

## Ablation and runtime

`ablation_2x2.tex` uses only the four fixed DEV cohorts. Its four arms are soft_joint, soft_transfer, centered_joint, centered_transfer; all are equal-group means.
`runtime.tex` uses measured final preparation time divided by the full number of windows. Old rows are explicitly cache I/O, not model-forward measurements; fresh rows are live model/matcher forwards.
Whole-job sums (seconds, including initialization/preparation/scoring; not parallel elapsed wall time):
- map_nusc_cal: N=15; {'native_inference': 0.0, 'matching_inference': 0.0, 'native_cache_io': 1.2021083710715175, 'matches_cache_io': 0.2446795618161559, 'candidate_joint': 38.93582233879715, 'candidate_refit': 5.269600270316005, 'candidate_total': 44.20542260911316, 'whole_jobs_sum': 72.41873011179268}
- map_tart_cal: N=64; {'native_inference': 0.0, 'matching_inference': 0.0, 'native_cache_io': 5.717384524643421, 'matches_cache_io': 0.8443649178370833, 'candidate_joint': 159.30635806638747, 'candidate_refit': 19.79757747426629, 'candidate_total': 179.10393554065377, 'whole_jobs_sum': 280.1354789612815}
- map_tum_observed: N=155; {'native_inference': 0.0, 'matching_inference': 0.0, 'native_cache_io': 15.319586340337992, 'matches_cache_io': 2.3422001907601953, 'candidate_joint': 379.87265525665134, 'candidate_refit': 48.09156291000545, 'candidate_total': 427.9642181666568, 'whole_jobs_sum': 682.2853782204911}
- map_fresh_tum: N=92; {'native_inference': 24.27537521161139, 'matching_inference': 57.403502316214144, 'native_cache_io': 0.0, 'matches_cache_io': 0.0, 'candidate_joint': 219.006947664544, 'candidate_refit': 28.25742136221379, 'candidate_total': 247.26436902675778, 'whole_jobs_sum': 500.81659761816263}
- pi3x_nusc_cal: N=15; {'native_inference': 0.0, 'matching_inference': 0.0, 'native_cache_io': 1.0373251596465707, 'matches_cache_io': 0.30448328889906406, 'candidate_joint': 62.12029583193362, 'candidate_refit': 8.048100891523063, 'candidate_total': 70.16839672345668, 'whole_jobs_sum': 108.03160143829882}
- pi3x_tart_cal: N=64; {'native_inference': 0.0, 'matching_inference': 0.0, 'native_cache_io': 4.839450593106449, 'matches_cache_io': 0.4960112040862441, 'candidate_joint': 258.13671098835766, 'candidate_refit': 33.699883189983666, 'candidate_total': 291.83659417834133, 'whole_jobs_sum': 447.98790221940726}
- pi3x_tum_observed: N=155; {'native_inference': 0.0, 'matching_inference': 0.0, 'native_cache_io': 11.834667617455125, 'matches_cache_io': 2.0969266956672072, 'candidate_joint': 606.9598983991891, 'candidate_refit': 79.48778935987502, 'candidate_total': 686.4476877590641, 'whole_jobs_sum': 1048.4867737852037}
- pi3x_fresh_tum: N=92; {'native_inference': 26.42477822676301, 'matching_inference': 60.25619135051966, 'native_cache_io': 0.0, 'matches_cache_io': 0.0, 'candidate_joint': 365.3054943634197, 'candidate_refit': 48.624064307659864, 'candidate_total': 413.9295586710796, 'whole_jobs_sum': 756.9910323517397}

## Input provenance

- DEV_CONTROLS_AGGREGATE.json: four complete DEV cohorts, six reviewed dense comparisons.
- FINAL_AGGREGATE.json: complete ten-job roster, eight equal-group cohort/model aggregates.
- DEV_SO3_DIAGNOSTIC.json: uniform scoring-only rotation diagnostic; original rotations remain in appendix tables.
- scale_transfer/runs/full_{backbone}_{domain}_s320_v1/per_case_scores.json: DEV joint and fixed 2x2 ablation.
- Missing DEV joint SO(3) is shown as -- unless the diagnostic input explicitly supplies it; it is never copied from another arm.
