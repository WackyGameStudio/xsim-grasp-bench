| | mujoco | isaac |
| :--- | ---: | ---: |
| success | 194/200 = 97.0% (95% CI 93.6%-98.6%) | 200/200 = 100.0% (95% CI 98.1%-100.0%) |

Same-pose agreement: both succeed 194, only mujoco 0, only isaac 6, both fail 0 (agreement 97.0%, exact McNemar p = 0.0312).

Cube still up at the end regardless of how it sits in the hand ('held'): mujoco 200/200, isaac 200/200 (agreement 100.0%, McNemar p = 1).

| metric (p50 / p95) | mujoco | isaac | mean paired diff (isaac - mujoco) |
| :--- | ---: | ---: | ---: |
| TCP error at pregrasp (mm) | 5.78 / 8.54 | 5.82 / 8.62 | 0.04 |
| TCP error at grasp (mm) | 6.09 / 8.64 | 6.13 / 8.72 | 0.04 |
| TCP error at lift (mm) | 9.32 / 11.93 | 9.47 / 12.13 | 0.15 |
| cube slip in grasp (mm) | 6.51 / 14.21 | 0.07 / 0.39 | -7.73 |
| cube rotation in grasp (deg) | 14.41 / 35.42 | 0.10 / 1.90 | -17.27 |
| lift height (mm) | 144.2 / 145.9 | 149.4 / 149.6 | 6.4 |
| cube push before grasp (mm) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
| cube rest height after settle (mm) | 24.892 / 24.892 | 25.000 / 25.000 | 0.108 |
| finger gap at end (mm) | 49.91 / 49.93 | 50.18 / 50.26 | 0.24 |
