# Cross-Sim Grasp Bench

[![ci](https://github.com/WackyGameStudio/xsim-grasp-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/WackyGameStudio/xsim-grasp-bench/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> Same robot asset, same controller, same timestep — MuJoCo vs Isaac Sim (PhysX), measured headless over hundreds of paired trials

한국어 | [English](README.en.md)

공개 로봇팔(MuJoCo Menagerie Franka Panda)의 파지 작업을 MuJoCo와 Isaac Sim에서 반복하는 검증 벤치입니다. 두 시뮬레이터에 **같은 자산, 같은 열린 루프 명령, 같은 시간 간격**을 넣고, 어디서 다른 판정을 내리는지 수치로 보여 줍니다. 그 과정에서 MJCF → USD 변환기의 단위 오류를 찾아 보정했고, 보정 전후 차이를 측정했습니다.

## 한눈에

| 질문 | 결과 | 상세 |
| :--- | :--- | :--- |
| 변환한 자산이 원본과 같은가 (A1) | Isaac MJCF importer 출력에서 **팔 drive 게인이 57.3배(180/π) 과대**였다. armature, 수동 감쇠, 그리퍼 구동도 빠져 있었다. MJCF에서 다시 계산해 보정하자 PhysX 런타임 값이 원본과 일치했고, 정적 처짐도 MuJoCo와 3% 이내로 맞았다(보정 전에는 10분의 1) | [A1](docs/experiments.md#a1--자산-변환-검사) |
| 운동학이 같은가 (K1) | 직접 짠 NumPy FK 대비 MuJoCo 오차 **1.6e-15 m**, Isaac(PhysX, float32)는 자기 베이스 기준 **8.4e-7 m**. 다만 고정 베이스 자체가 팔 무게에 29 µm 처져 있었다 | [K1](docs/experiments.md#k1--운동학-교차-검증) |
| 같은 명령, 같은 자세 200개에서 판정이 같은가 (X1) | 성공률 MuJoCo **194/200**, Isaac **200/200**. 같은 자세 기준 일치율 97%, 불일치 6건은 모두 "MuJoCo만 실패"(exact McNemar p = 0.031). 큐브가 손에 들려 있는지(held)로 보면 둘 다 200/200 | [X1](docs/experiments.md#x1--같은-자세-같은-명령-두-시뮬레이터) |
| 차이는 어디서 오나 | 팔 추종 오차는 거의 같다(lift 시점 p50 9.3 vs 9.5 mm). 차이는 **접촉**에서 난다. 들어 올리는 동안 큐브가 손 안에서 MuJoCo는 6.5 mm 밀리고 14° 돌며, Isaac은 0.07 mm, 0.1°다. MuJoCo 실패 6건은 모두 로봇에 가까운 띠(x < 0.40 m)에 몰려 있다 | [X1](docs/experiments.md#x1--같은-자세-같은-명령-두-시뮬레이터) |
| 어떤 조건에서 갈라지나 (X2) | 파지 여유가 분명한 조건(가벼운 큐브는 둘 다 성공, 무거운 큐브는 둘 다 실패)에서는 일치한다. **경계 구간에서만 갈라진다.** 마찰 1.0, 0.2 kg에서 MuJoCo 0.20 vs Isaac 1.00 | [X2](docs/experiments.md#x2--어디서-갈라지나-마찰--질량) |
| 보정하지 않았다면 (ablation) | importer 출력을 그대로 쓰면 그리퍼가 움직이지 않아 **0/200**이다. 팔은 57배 딱딱해서 추종 오차가 MuJoCo의 1/3로 "더 정확해" 보인다. 검사 없이 비교했다면 두 가지 모두 잘못된 결론이 된다 | [X1 ablation](docs/experiments.md#x1-ablation--보정-없이-돌렸다면) |
| 재현되는가 (R1) | 같은 seed로 반복하면 MuJoCo는 궤적 해시가 일치한다. Isaac도 일치한다. 처음에는 같은 자세라도 앞 에피소드에 따라 궤적이 달라졌는데, 에피소드마다 PhysX 장면을 새로 만들도록 고쳤다. 기기를 바꾸면 비트가 바뀐다. 같은 OS 안에서는 CPU가 아니라 OpenBLAS와 NumPy가 고르는 SIMD 커널이 비트를 정한다. 커널을 강제로 맞추면 다른 CPU의 결과가 비트 단위로 재현된다. OS가 다르면 같은 명령 계획을 재생해도 비트가 다르다(MuJoCo Linux·Windows 빌드 차이). 그래도 판정은 항상 같고 지표 차이는 1e-11 이하다. CI가 push마다 이 비교를 허용오차로 판정한다 | [R1](docs/experiments.md#r1--결정론) |

![paired episode 111](docs/media/x1_pair_111_grip.gif)

자세 #111: 같은 명령을 받은 두 시뮬레이터의 궤적을 같은 렌더러(MuJoCo)로 그렸다. MuJoCo(왼쪽)에서는 큐브가 손 안에서 돌아가 실패(slipped)했고, Isaac(오른쪽)에서는 반듯하게 잡혔다.

![live runs, each with its own renderer](docs/media/x1_live_111.gif)

같은 자세를 각 시뮬레이터가 직접 실행하며 자기 렌더러로 그린 화면이다. 오른쪽은 Isaac Sim이 PhysX로 에피소드를 돌리는 동안 RTX 렌더러로 캡처했고, 렌더링하며 돌린 에피소드의 궤적 해시가 X1 기록과 같다([render.json](results/render/20261127/isaac_111/render.json)).

**데모 영상 (57 s)**: [docs/media/xsim_grasp_bench_demo.mp4](docs/media/xsim_grasp_bench_demo.mp4) — 두 시뮬레이터 실행 화면, 손 안 회전, 변환 검사(A1), 보정 없이 돌린 Isaac(그리퍼가 닫히지 않음), X1·X2 결과, 결정론

![X1 paired comparison](results/x1/20261126/compare_mujoco_isaac/compare.png)

![A1 conversion audit](results/a1/20261126/a1_audit.png)

## 설계

```
MJCF (Menagerie Panda, pinned) ──┬── MuJoCo 3.12 (MjSpec + cube)
                                 └── Isaac MJCF importer → USD → fixups (from MJCF) → Isaac Sim 6.2 / PhysX
                                                     ▲
common Python (numpy only): MJCF reader · FK/Jacobian · DLS IK · open-loop pick plan · metrics · stats
                                                     ▼
            per-episode JSONL (same schema) → paired comparison (2x2, McNemar, distributions)
```

- **제어기는 시뮬레이터 밖에 있고 열린 루프다.** 큐브 자세로부터 IK로 제어 주기마다의 관절 목표 표를 만들고, 두 시뮬레이터에 똑같이 넣는다. 피드백 제어였다면 제어기가 차이를 흡수해 버린다.
- **자산 원본은 하나(MJCF)다.** 변환 손실은 A1이 잰다. 보정값은 하드코딩하지 않고 MJCF에서 다시 계산한다.
- **지표는 시뮬레이터가 보고한 관절각과 큐브 자세만으로 계산한다.** TCP는 측정 관절각에 같은 FK를 적용해 얻는다.
- **결과마다 manifest를 남긴다.** seed, git 커밋, 자산 SHA-256, 시뮬레이터 버전·설정, 보정 내역이 들어간다.

자세한 대응표(구동 모델, 마찰 결합 규칙 등)는 [docs/design.md](docs/design.md)에 있다.

### v1.1 확장 (Omniverse Kit Extension · ROS 2 Jazzy)

- **Omniverse Kit Extension (`xsim.grasp.auditor`)** ([docs/kit_extension.md](docs/kit_extension.md)): A1의 MJCF→USD 감사·보정 로직을 `omni.ext.IExt` + `omni.ui.Window` 확장(`exts/xsim.grasp.auditor/`)으로 패키징해 Isaac Sim 6.2 스테이지에서 직접 검증했다(9개 관절 36개 항목 중 보정 전 불일치 29건 → 보정 후 0건, [audit_ext_verify.json](results/ext/audit_ext_verify.json)).
- **ROS 2 Jazzy 연동 (`xsim_grasp_ros2`)** ([docs/ros2.md](docs/ros2.md)): `panda.xml`과 `1e-6 m` 이내로 일치하는 URDF + `robot_state_publisher`, `/joint_states`, `FollowJointTrajectory` Action 서버/클라이언트(`ros2/xsim_grasp_ros2/`)를 구축해 Ubuntu 24.04 `ros2-jazzy` CI 및 `ros2 bag`으로 검증했다.
- **설계 기록**: [docs/adr.md](docs/adr.md)

### v2.0 확장 (비전 지각 · 다중객체/장애물 BiRRT · 폐루프 접촉 제어 · C++20 ROS 2 · Kit QA v2 · SDG)

| 모듈 / 실험 | 결과 | 상세 |
| :--- | :--- | :--- |
| **V1** 카메라·깊이 역투영 교차 감사 | 상단면 필터링 기반 3D 포즈 추정 오차: MuJoCo **p50 0.270 mm / 0.202°** (`n=20`), Isaac Sim **p50 0.054 mm / 0.118°** (`n=10`), 시뮬레이터 간 역투영 차이 **p50 0.147 mm / 0.000°**. USD 기본 near-clip(1.0 m) 결함 규명 및 0.05 m 보정 | [V1](docs/experiments.md#v1--카메라깊이-역투영-교차-감사) |
| **V2** 비전 폐루프 파지 & 노이즈 민감도 | Oracle `cube_pose` 없이 RGB-D 추정만으로 파지: MuJoCo **96/100 (96.0%, xy_err p50 0.12 mm)**, Isaac Sim **20/20 (100%, xy_err p50 0.06 mm)**. 깊이 노이즈(`0–5 mm`) × Hand-Eye 바이어스(`0–15 mm`) 20셀 스윕으로 80 mm 개구 여유 내 강건성 확인 | [V2](docs/experiments.md#v2--비전-기반-파지--민감도) |
| **M1** 다중객체 Pick-and-Place & BiRRT | 3종 물체(Cube·Cylinder·Box) + `0.16 m` 중앙 장애물: 직선 IK 기준선 **0/45 (충돌 45/45)** vs 수직 자세 제약 BiRRT **MuJoCo 40/45 (88.9%, `open` 직전 파지 유지 43/45 = 95.6%, 충돌 0/45)** · **Isaac Sim 9/9 (100%, 충돌 0/9)**, 배치 오차 p50 `9.1–17.2 mm`. X2 경계(`μ=0.5, 0.1 kg`) 폐루프 접촉 제어: `13/20 → 14/20` (`max_contact p50 2.85 N`) | [M1](docs/experiments.md#m1--다중객체-pick-and-place--충돌-회피) |
| **C1** C++20 ROS 2 실시간 제어 & MoveIt 2 | `ros2/xsim_grasp_cpp` (C++20 FK/Jacobian/DLS-IK + 200 Hz 노드 + `gtest` 3/3) + `PointCloud2` 비전 파이프라인 + MoveIt 2 설정(`config/moveit/`). 1,000회 IK 지연: Python **p50 10,629 µs (86.5 Hz)** vs C++20 **p50 13.74 µs (50,714 Hz, 773.5× 가속)**. WSL2 비전→C++→`FollowJointTrajectory` E2E (`0.486 ms` 계획, `ros2 bag` 537 msgs) | [docs/ros2.md](docs/ros2.md) |
| **Kit Ext v2 & SDG** | `xsim.grasp.auditor`에 카메라 near-clip·충돌/마찰 감사 추가(47개 항목 `1 → 0` 불일치, [audit_ext_v2_verify.json](results/ext/audit_ext_v2_verify.json)). `xsim-sdg/v1` 스키마로 MuJoCo 15/15·Isaac Sim 5/5 RGB-D+Mask+3D BBox 데이터셋 출력 | [docs/kit_extension.md](docs/kit_extension.md) |

![V2 vision-in-the-loop grasp](docs/media/v2_vision_grasp.gif)

![M1 obstacle avoidance pick-and-place](docs/media/m1_pick_place_obstacle.gif)

![M1 results](results/m1/m1_pick_place.png)

![C1 latency comparison](results/c1/cpp_vs_python_latency.png)

![V2 sensitivity](results/v2/v2_noise_sensitivity.png)

![Isaac Sim 6.2 Live Kit Extension audit before vs after fixups](docs/images/kit_ext_audit_before_after.png)

![ROS 2 Jazzy FollowJointTrajectory grasp replay](docs/media/ros2_panda_grasp.gif)

## 실행

```powershell
# MuJoCo 쪽 (numpy + mujoco)
uv sync
uv run pytest
uv run python -m xsim_bench.experiments.k1 --n 1000 --seed 0
uv run python -m xsim_bench.experiments.x1 --backend mujoco --n 200 --seed 0
# R1: 같은 기기 반복 / 기준 기기의 명령 계획을 그대로 재생
uv run python -m xsim_bench.experiments.x1 --backend mujoco --n 20 --seed 0 --repeat 2 --tag local
uv run python -m xsim_bench.experiments.x1 --backend mujoco --n 20 --seed 0 --repeat 2 --tag local-replay --plans results/r1/20261126/mujoco/plans.npz
```

```powershell
# Isaac Sim 쪽 (Isaac Sim 6.2 Python 환경에서, EULA 동의 후)
$env:OMNI_KIT_ACCEPT_EULA = "YES"
<isaac-python> tools/isaac_entry.py convert          # MJCF -> USD (assets/usd/, git 제외)
<isaac-python> tools/isaac_entry.py a1
<isaac-python> tools/isaac_entry.py x1 --backend isaac --n 200 --seed 0
<isaac-python> tools/isaac_entry.py render --index 111 --out results/logs/render_111   # RTX 프레임 + 궤적 해시 대조
```

```powershell
# 비교와 그림 (프로젝트 환경)
uv run python -m xsim_bench.experiments.compare --tag 20261126
```

## 구조

```
assets/franka_emika_panda/   Menagerie 고정 사본 (Apache-2.0, SOURCE.md)
src/xsim_bench/
  kinematics/   MJCF 리더, FK, 기하 Jacobian, DLS IK        (numpy)
  control/      열린 루프 파지 계획                          (numpy)
  episode.py    에피소드 실행, 시뮬레이터 무관 지표          (numpy)
  backends/     MuJoCo, Isaac Sim (같은 인터페이스)
  isaac/        MJCF→USD 변환, 보정(fixups), PhysX 장면, RTX 렌더(render.py)
  experiments/  K1, K2, A1(+a1_plot), X1(+R1), X2, compare
tools/          isaac_entry.py (Isaac Python 진입점), render_traj.py (MuJoCo 렌더러 GIF·프레임), ci_cross_os.py (기기 간 비교), spike_gc0/
results/        실험별 manifest.json, summary.json, episodes.jsonl, 그림, render/ (렌더링 실행의 해시 대조)
docs/           design.md, experiments.md, mjcf_import_spike.md, media/ (GIF, 데모 영상)
```

## 버전

| 항목 | 버전 |
| :--- | :--- |
| Python | 3.12 |
| MuJoCo | 3.12.0 |
| Isaac Sim | 6.2.0, `isaacsim.asset.importer.mjcf` 3.13.0 (mujoco-usd-converter 0.6.1), PhysX TGS, CPU |
| 로봇 모델 | MuJoCo Menagerie `franka_emika_panda` @ `eea4c74` |
| 하드웨어 | RTX 5060 Laptop 8 GB, Windows 11 |

## 한계

- 시뮬레이터 간 비교(sim-to-sim)이며 실물 로봇 검증은 없다. 따라서 "어느 쪽이 맞나"가 아니라 **불일치와 민감도**를 보고한다.
- 수치는 Menagerie 모델 기준이다. 이 모델의 그리퍼는 손가락당 약 1.25 N으로 실물보다 훨씬 약하다.
- 작업은 위에서 잡기 하나, 물체는 5 cm 정육면체 하나다.
- Isaac Sim은 8 GB GPU 노트북에서 CPU PhysX로 돌렸다(공식 최소 사양 16 GB 미달). 속도 수치(MuJoCo 약 21,000 vs Isaac 약 210 physics steps/s, Python 루프 포함)는 같은 PC에서 다른 작업과 함께 측정한 참고값이다.
- CI(`.github/workflows/ci.yml`, Ubuntu와 Windows)는 MuJoCo 계층만 다룬다. push마다 단위 테스트, K1, R1, 기기 간 비교를 돌린다. Isaac Sim 쪽은 GPU 워크스테이션에서 `tools/isaac_entry.py`로만 돌릴 수 있다.

## 라이선스

- 코드·문서·결과: MIT ([LICENSE](LICENSE))
- `assets/franka_emika_panda/`: Apache License 2.0 (MuJoCo Menagerie, [SOURCE.md](assets/franka_emika_panda/SOURCE.md))
