| | mujoco | isaac_nofix |
| :--- | ---: | ---: |
| success | 194/200 = 97.0% (95% CI 93.6%-98.6%) | 0/200 = 0.0% (95% CI 0.0%-1.9%) |

Same-pose agreement: both succeed 0, only mujoco 194, only isaac_nofix 0, both fail 6 (agreement 3.0%, exact McNemar p = 7.97e-59).

Cube still up at the end regardless of how it sits in the hand ('held'): mujoco 200/200, isaac_nofix 0/200 (agreement 0.0%, McNemar p = 1.24e-60).

| metric (p50 / p95) | mujoco | isaac_nofix | mean paired diff (isaac_nofix - mujoco) |
| :--- | ---: | ---: | ---: |
| TCP error at pregrasp (mm) | 5.78 / 8.54 | 1.79 / 2.18 | -3.92 |
| TCP error at grasp (mm) | 6.09 / 8.64 | 2.57 / 2.72 | -3.56 |
| TCP error at lift (mm) | 9.32 / 11.93 | 3.05 / 3.22 | -6.25 |
| cube slip in grasp (mm) | 6.51 / 14.21 | 149.95 / 149.96 | 142.11 |
| cube rotation in grasp (deg) | 14.41 / 35.42 | 0.01 / 0.02 | -17.62 |
| lift height (mm) | 144.2 / 145.9 | 0.0 / 0.0 | -143.0 |
| cube push before grasp (mm) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 |
| cube rest height after settle (mm) | 24.892 / 24.892 | 25.000 / 25.000 | 0.108 |
| finger gap at end (mm) | 49.91 / 49.93 | 79.97 / 80.00 | 29.86 |
