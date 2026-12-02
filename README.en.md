# Cross-Sim Grasp Bench

[![ci](https://github.com/WackyGameStudio/xsim-grasp-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/WackyGameStudio/xsim-grasp-bench/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> Same robot asset, same controller, same timestep — MuJoCo vs Isaac Sim (PhysX), measured headless over hundreds of paired trials

[한국어](README.md) | English

A verification bench that runs the same grasp task with a public robot arm (MuJoCo Menagerie Franka Panda) in MuJoCo
and in Isaac Sim. Both simulators get **the same asset, the same open-loop commands and the same timestep**, and the
bench shows in numbers where they reach different outcomes. Along the way it found a unit error in the MJCF → USD
converter, corrected it, and measured what the error would have done to the comparison.

## At a glance

| Question | Result | Details |
| :--- | :--- | :--- |
| Is the converted asset the same robot? (A1) | The Isaac MJCF importer wrote the **arm drive gains 57.3× too high (180/π)**: radian-based gains in a degree-based field. Armature, passive damping and the gripper actuation were missing too. Recomputing them from the MJCF made the PhysX runtime values match the original, and static sag now agrees with MuJoCo within 3% (one tenth before) | [A1](docs/experiments.md#a1--자산-변환-검사) |
| Same kinematics? (K1) | Hand-written NumPy FK vs MuJoCo: **1.6e-15 m**. Isaac (PhysX, float32) in its base frame: **8.4e-7 m**; the fixed base itself sags 29 µm under the arm's weight | [K1](docs/experiments.md#k1--운동학-교차-검증) |
| Same commands, same 200 poses: same outcome? (X1) | Success MuJoCo **194/200**, Isaac **200/200**. 97% paired agreement; all 6 disagreements are "MuJoCo only fails" (exact McNemar p = 0.031). Counting "cube held" both are 200/200 | [X1](docs/experiments.md#x1--같은-자세-같은-명령-두-시뮬레이터) |
| Where does the difference come from? | Arm tracking is the same (lift p50 9.3 vs 9.5 mm). The difference is **contact**: while lifting, the cube shifts 6.5 mm and turns 14° in MuJoCo's hand, 0.07 mm and 0.1° in Isaac's. All 6 MuJoCo failures lie in the band closest to the robot (x < 0.40 m) | [X1](docs/experiments.md#x1--같은-자세-같은-명령-두-시뮬레이터) |
| Under which conditions do they diverge? (X2) | They agree when the grip margin is clear (light cubes: both succeed; heavy: both fail) and **diverge only in the boundary band**: friction 1.0, 0.2 kg gives MuJoCo 0.20 vs Isaac 1.00 | [X2](docs/experiments.md#x2--어디서-갈라지나-마찰--질량) |
| Without the fix-ups? (ablation) | With the importer output as is, the gripper never moves: **0/200**. The 57× stiffer arm tracks 3× "better" than MuJoCo. Without the audit both would have become wrong conclusions | [X1 ablation](docs/experiments.md#x1-ablation--보정-없이-돌렸다면) |
| Is it reproducible? (R1) | Same seed → identical trajectory hashes in MuJoCo and in Isaac (Isaac needed a fresh PhysX scene per episode: the contact cache made episodes depend on the previous one). Across machines, bits change: within one OS the SIMD kernels chosen by OpenBLAS and NumPy decide them (forcing the kernels reproduces another CPU's bits); across OSes the MuJoCo Linux and Windows builds differ even when replaying the same plans. Outcomes are always the same and metrics differ by ≤ 1e-11. CI checks this with tolerances on every push | [R1](docs/experiments.md#r1--결정론) |

![paired episode 111](docs/media/x1_pair_111_grip.gif)

Pose #111: both simulators' trajectories drawn by the same renderer (MuJoCo). In MuJoCo (left) the cube turns in the
hand and the grasp fails (slipped); in Isaac (right) it is held straight.

![live runs, each with its own renderer](docs/media/x1_live_111.gif)

The same pose run live by each simulator and drawn by its own renderer. The right side was captured with Isaac Sim's
RTX renderer while PhysX ran the episode; the rendered run has the same trajectory hash as the recorded X1 run
([render.json](results/render/20261127/isaac_111/render.json)).

**Demo video (57 s)**: [docs/media/xsim_grasp_bench_demo.mp4](docs/media/xsim_grasp_bench_demo.mp4) — both simulators
running, in-hand rotation, the conversion audit (A1), Isaac without the fix-ups (gripper never closes), X1 and X2
results, determinism.

![X1 paired comparison](results/x1/20261126/compare_mujoco_isaac/compare.png)

![A1 conversion audit](results/a1/20261126/a1_audit.png)

## Design

```
MJCF (Menagerie Panda, pinned) ──┬── MuJoCo 3.12 (MjSpec + cube)
                                 └── Isaac MJCF importer → USD → fixups (from MJCF) → Isaac Sim 6.2 / PhysX
                                                     ▲
common Python (numpy only): MJCF reader · FK/Jacobian · DLS IK · open-loop pick plan · metrics · stats
                                                     ▼
            per-episode JSONL (same schema) → paired comparison (2x2, McNemar, distributions)
```

- **The controller lives outside the simulators and is open loop.** IK turns the cube pose into a table of joint
  targets per control step, fed identically to both simulators. A feedback controller would absorb the differences.
- **One asset source (MJCF).** A1 measures conversion losses; corrections are recomputed from the MJCF, not hard-coded.
- **Metrics use only what the simulator reports** (joint angles, cube pose); the TCP comes from the same FK applied
  to the measured joints.
- **Every result has a manifest**: seed, git commit, asset SHA-256, simulator versions and settings, applied fix-ups.

The full correspondence table (drive model, friction combine rules, …) is in [docs/design.md](docs/design.md).

### v1.1 Extensions (Omniverse Kit Extension · ROS 2 Jazzy)

- **Omniverse Kit Extension (`xsim.grasp.auditor`)** ([docs/kit_extension.md](docs/kit_extension.md)): Packages the A1 MJCF-to-USD audit & fixup logic into an `omni.ext.IExt` + `omni.ui.Window` extension (`exts/xsim.grasp.auditor/`), verified headless against Isaac Sim 6.2 (36 audited drive/armature fields across 9 joints: 29 mismatches before fixups → 0 after, [audit_ext_verify.json](results/ext/audit_ext_verify.json)).
- **ROS 2 Jazzy Package (`xsim_grasp_ros2`)** ([docs/ros2.md](docs/ros2.md)): Kinematic URDF matching `panda.xml` within `1e-6 m`, `robot_state_publisher`, `/joint_states`, and a `FollowJointTrajectory` action server/client (`ros2/xsim_grasp_ros2/`) verified in `osrf/ros:jazzy-ros-base` CI and `ros2 bag`.
- **Architecture Decision Records**: [docs/adr.md](docs/adr.md)

## Run

```powershell
# MuJoCo side (numpy + mujoco)
uv sync
uv run pytest
uv run python -m xsim_bench.experiments.k1 --n 1000 --seed 0
uv run python -m xsim_bench.experiments.x1 --backend mujoco --n 200 --seed 0
# R1: repeat on one machine / replay the reference machine's plans
uv run python -m xsim_bench.experiments.x1 --backend mujoco --n 20 --seed 0 --repeat 2 --tag local
uv run python -m xsim_bench.experiments.x1 --backend mujoco --n 20 --seed 0 --repeat 2 --tag local-replay --plans results/r1/20261126/mujoco/plans.npz
```

```powershell
# Isaac Sim side (Isaac Sim 6.2 Python, after accepting the EULA)
$env:OMNI_KIT_ACCEPT_EULA = "YES"
<isaac-python> tools/isaac_entry.py convert          # MJCF -> USD (assets/usd/, not in git)
<isaac-python> tools/isaac_entry.py a1
<isaac-python> tools/isaac_entry.py x1 --backend isaac --n 200 --seed 0
<isaac-python> tools/isaac_entry.py render --index 111 --out results/logs/render_111   # RTX frames + trajectory hash check
```

```powershell
# Comparison and figures (project environment)
uv run python -m xsim_bench.experiments.compare --tag 20261126
uv run python -m xsim_bench.experiments.a1_plot --tag 20261126
```

## Versions

| Item | Version |
| :--- | :--- |
| Python | 3.12 |
| MuJoCo | 3.12.0 |
| Isaac Sim | 6.2.0, `isaacsim.asset.importer.mjcf` 3.13.0 (mujoco-usd-converter 0.6.1), PhysX TGS, CPU |
| Robot model | MuJoCo Menagerie `franka_emika_panda` @ `eea4c74` |
| Hardware | RTX 5060 Laptop 8 GB, Windows 11 |

## Limitations

- Sim-to-sim only, no real robot. The bench reports **disagreement and sensitivity**, not which simulator is right.
- Numbers are for the Menagerie model, whose gripper squeezes about 1.25 N per finger, far weaker than the real one.
- One task (top grasp) and one object (5 cm cube).
- Isaac Sim ran with CPU PhysX on an 8 GB laptop GPU (below the official 16 GB minimum). Speed figures (MuJoCo about
  21,000 vs Isaac about 210 physics steps/s, Python loop included) are indicative only.
- CI (Ubuntu and Windows) covers the MuJoCo layer: unit tests, K1, R1 and the cross-machine comparison on every push.
  The Isaac Sim side runs only on a GPU workstation through `tools/isaac_entry.py`.

## License

- Code, docs and results: MIT ([LICENSE](LICENSE))
- `assets/franka_emika_panda/`: Apache License 2.0 (MuJoCo Menagerie, [SOURCE.md](assets/franka_emika_panda/SOURCE.md))
