# 실험

모든 수치는 `results/<실험>/<tag>/`의 `summary.json`과 `manifest.json`에서 나왔다. manifest에는 seed, git 커밋, 자산 SHA-256, 시뮬레이터 버전·설정, Isaac 보정 내역이 들어 있다. 이 문서의 수치는 tag `20261126` 기준이다.

공통 조건은 다음과 같다.
- 물리 dt 2 ms, 제어 dt 20 ms
- MuJoCo 3.12.0
- Isaac Sim 6.2.0 (PhysX TGS, CPU, 관절 solver 32/1 반복)
- 큐브 5 cm, 0.1 kg, 마찰 1.0 (X2 제외)

## K1 — 운동학 교차 검증

**질문.** 두 시뮬레이터가 같은 관절각에서 같은 링크 자세를 내는가?

**방법.**
- 관절 한계 안에서 균일 무작위로 뽑은 자세 1,000개를 쓴다 (seed 0).
- 기준은 MJCF 형식 규칙만으로 직접 짠 NumPy FK다.
- 각 시뮬레이터의 링크 원점 위치·자세를 이 기준과 비교한다. MuJoCo는 `mj_kinematics`로, Isaac은 관절을 순간이동시킨 뒤 PhysX 링크 자세를 읽는다.

**결과** (링크 11개 전체, 최대 오차).

| 열 | 위치 | 자세 | TCP | 비고 |
| :--- | ---: | ---: | ---: | :--- |
| MuJoCo | 1.6e-15 m | 1.5e-15 rad | 1.7e-15 m | TCP 기하 Jacobian도 `mj_jac`와 4.9e-15 이내 |
| Isaac, 월드 기준 | 4.7e-5 m | 2.4e-5 rad | 4.8e-5 m | 오차 대부분이 고정 베이스(link0) 자체의 일정한 어긋남 |
| Isaac, 자기 link0 기준 | **8.4e-7 m** | **2.0e-6 rad** | 9.2e-7 m | float32 수준 |

- MuJoCo는 반올림 수준으로 일치한다. 따라서 직접 짠 FK를 시뮬레이터와 무관한 기준으로 쓸 수 있다.
- Isaac에서는 고정 베이스 link0가 원점에서 평균 **29 µm, 2.2e-5 rad** 벗어나 있었다. 월드 고정 조인트가 구속 조건으로 풀리면서 팔 무게에 미세하게 처진 것으로 보인다.
- 이 어긋남을 빼고 보면 변환된 USD의 운동학은 원본과 float32 정밀도 안에서 같다.

## K2 — 도달 가능 영역

**질문.** 작업 영역 전체에서 pregrasp → grasp → lift IK 체인이 풀리는가?

**방법.**
- x 0.20–0.80 m, y ±0.40 m를 2.5 cm 간격으로 나눈다.
- yaw는 −45°, 0°, +45° 세 가지다.
- home 자세를 시드로 DLS IK를 푼다. IK는 관절 한계를 반영하고, 영공간에서 home 자세 쪽으로 당긴다.

**결과.**
- 작업 영역(x 0.35–0.65, y ±0.25, yaw ±45°) 819칸이 **모두 도달 가능**하다.
- 관절 한계 여유는 최소 6.2%(관절 범위 대비), IK는 최대 31회 반복에서 수렴했다.
- 전체 격자 기준 도달률은 86.3%다.

![K2](../results/k2/20261126/k2_reachability.png)

## A1 — 자산 변환 검사

**질문.** Isaac Sim MJCF importer가 만든 USD는 원본 MJCF와 같은 로봇인가?

**방법.** 항목 90개를 네 단계에서 읽어 비교한다.
1. MJCF 기대값: 직접 짠 리더로 계산
2. USD에 기록된 값
3. 보정 전 PhysX 런타임 판독값
4. 보정 후 PhysX 런타임 판독값

판정 기준은 다음과 같다.
- match: 보정 전에도 일치
- fixed: 보정 후 일치
- mismatch: 보정 후에도 불일치

**결과: match 50, fixed 40, mismatch 0** ([전체 표](../results/a1/20261126/a1_table.md)).

![A1 audit](../results/a1/20261126/a1_audit.png)

왼쪽: PhysX에서 다시 읽은 팔 drive 강성(로그 축). 변환 직후 값이 모든 관절에서 정확히 180/π배다. 가운데·오른쪽: 관절별 오차. 변환 직후의 Isaac은 팔이 57배 딱딱해 중력 처짐과 계단 응답 오차가 MuJoCo의 약 1/10이고, 보정 후에는 관절별로 MuJoCo와 겹친다. 그림은 `uv run python -m xsim_bench.experiments.a1_plot --tag 20261126`로 summary.json에서 다시 만든다.

| 항목 | MJCF | 변환 직후 PhysX | 보정 후 PhysX |
| :--- | ---: | ---: | ---: |
| 질량·주관성·COM (11 링크), 관절 한계 (9), 팔 토크 한계 | | 일치 | 일치 |
| 팔 drive 강성 (joint1, N·m/rad) | 4500 | **257,831 (×180/π)** | 4500 |
| 팔 drive 감쇠 (joint1, servo 450 + 수동 1) | 451 | 25,783 | 451 |
| armature (9 관절) | 0.1 | 0 | 0.1 |
| 손가락 drive (텐던 servo 분할) | 50 N/m, 6 N·s/m, 50 N | 0, 0, 무한대 | 50, 6, 50 |
| 손가락 결합 (equality → mimic) | 결합 | 결합 | 결합 |
| 정적 처짐, home 1 s (MuJoCo 기준 6.58 mrad) | | 0.62 mrad | **6.80 mrad** |
| joint4 +0.3 rad 계단 후 오차 (MuJoCo 6.12 mrad) | | 0.64 mrad | 6.34 mrad |

- **원인.** 변환 유틸이 MuJoCo의 kp(N·m/rad)를 UsdPhysics 각도 drive 필드에 그대로 썼다. 그런데 그 필드는 degree 기준이다.
  - 같은 변환기가 `newton:damping`은 degree 기준으로 환산해 기록했다(1 → 0.01745).
  - 즉 단위 규약을 알고 있으면서 PhysX drive에만 적용하지 않은 것으로 보인다.
- **보정 방식.** `isaac/fixups.py`가 MJCF에서 기대값을 다시 계산해 덮어쓴다.
  - 수동 관절 감쇠는 PhysX에 대응 필드가 없다. 목표 속도가 항상 0이라 drive 감쇠와 등가이므로, drive 감쇠에 더한다.
  - 텐던에 걸린 그리퍼 servo(kp 100 N/m, 평균 개구 기준)는 계수 0.5로 손가락마다 나눈다.
- 스파이크 단계의 상세 기록: [mjcf_import_spike.md](mjcf_import_spike.md)

## X1 — 같은 자세, 같은 명령, 두 시뮬레이터

**질문.** 무작위 큐브 자세 200개(seed 0)에 같은 열린 루프 명령을 넣었을 때 두 시뮬레이터의 판정이 같은가?

**판정 기준.**
- 성공: hold가 끝났을 때 큐브가 10 cm 이상 들려 있고, TCP와 큐브 중심 거리가 20 mm 미만.
- held(보조 지표): 위치와 무관하게 큐브가 들려 있음.

**결과** ([표](../results/x1/20261126/compare_mujoco_isaac/table.md), [그림](../results/x1/20261126/compare_mujoco_isaac/compare.png)).

| | MuJoCo | Isaac Sim (보정 후) |
| :--- | ---: | ---: |
| 성공 | 194/200 = 97.0% (95% CI 93.6–98.6%) | 200/200 = 100% (95% CI 98.1–100%) |
| held | 200/200 | 200/200 |
| 같은 자세 쌍대 비교 | 둘 다 성공 194, Isaac만 성공 6, MuJoCo만 성공 0 | exact McNemar p = 0.031 |

| 지표 (p50 / p95) | MuJoCo | Isaac | 평균 쌍대 차이 |
| :--- | ---: | ---: | ---: |
| TCP 오차, pregrasp (mm) | 5.78 / 8.54 | 5.82 / 8.62 | +0.04 |
| TCP 오차, grasp (mm) | 6.09 / 8.64 | 6.13 / 8.72 | +0.04 |
| TCP 오차, lift (mm) | 9.32 / 11.93 | 9.47 / 12.13 | +0.15 |
| 손 안 큐브 변위 (mm) | 6.51 / 14.21 | 0.07 / 0.39 | −7.73 |
| 손 안 큐브 회전 (deg) | 14.4 / 35.4 | 0.10 / 1.90 | −17.3 |
| 들린 높이 (mm) | 144.2 / 145.9 | 149.4 / 149.6 | +6.4 |
| 정지 후 큐브 높이 (mm) | 24.892 | 25.000 | +0.108 |
| 끝 손가락 간격 (mm) | 49.91 / 49.93 | 50.18 / 50.26 | +0.24 |

**해석.**
- **팔은 같다.** 같은 명령에 대한 TCP 추종 오차가 0.04–0.15 mm 차이로 겹친다. 보정이 구동 모델을 실제로 맞췄다는 뜻이다(A1).
- **차이는 접촉에서 난다.**
  - 들어 올리는 1.2 s와 유지 1 s 동안 MuJoCo는 큐브가 손 안에서 수 mm 밀리고 십수 도 돈다. PhysX는 거의 고정된다.
  - MuJoCo 실패 6건은 모두 큐브는 들고 있지만 손 안에서 74–103° 돌아가 중심이 20 mm 넘게 벗어난 경우다(`slipped`).
- MuJoCo의 정지 높이가 0.108 mm 낮은 것은 soft contact의 침투다. 끝 손가락 간격 차이(0.24 mm)도 같은 계열의 접촉 모델 차이로 보인다.
- **실패 위치가 몰려 있다.**
  - MuJoCo 실패 6건은 모두 로봇에 가까운 띠(x < 0.40 m)에 있다. 그 띠 31건 중 6건이고, 나머지 169건 중에서는 0건이다.
  - MuJoCo의 손 안 회전은 x와 음의 상관(r = −0.41), 잡는 |yaw|와 양의 상관(r = +0.44)이 있다.
  - 원인은 이 실험만으로는 특정하지 않는다.
- 성공 판정의 TCP 기준점(flange + 103.4 mm)은 손가락 패드 중심보다 0.5 mm 아래에 있다. TCP를 0.1029 m로 바꾸면 MuJoCo 성공이 194 → 193으로 바뀐다(중심 기준 20 mm 근처 1건). 두 시뮬레이터에 똑같이 적용되므로 비교의 공정성은 바뀌지 않는다.

![GIF](media/x1_pair_111_grip.gif)

위 GIF는 자세 #111이다(MuJoCo: slipped, Isaac: 성공). 두 패널 모두 MuJoCo 렌더러로 그렸고, 각 시뮬레이터가 기록한 관절각과 큐브 자세만 다르다. 카메라는 손가락이 닫히는 축 방향에 두었다. 그래서 들어 올리는 동안 큐브가 패드 축을 중심으로 도는 모습(MuJoCo 103°, Isaac 0.4°)이 화면 안에서 보인다.

```powershell
uv run python tools/render_traj.py results/traj/20261126/mujoco/traj_111.npz results/traj/20261126/isaac/traj_111.npz `
    --labels "MuJoCo 3.12" "Isaac Sim 6.2 (PhysX)" --view grip-axis --elevation -10 --distance 0.6 --lookat-z 0.11 `
    --size 320 240 --colors 64 --stride 3 --hold-frames 20 --out docs/media/x1_pair_111_grip.gif
```

![live runs, each with its own renderer](media/x1_live_111.gif)

같은 자세 #111을 각 시뮬레이터가 **직접 실행하며** 자기 렌더러로 그린 화면이다. 왼쪽은 MuJoCo 궤적을 MuJoCo 렌더러로, 오른쪽은 Isaac Sim이 PhysX로 에피소드를 실행하는 동안 RTX 렌더러로 캡처한 프레임이다(`src/xsim_bench/isaac/render.py`). 오른쪽 프레임은 Replicator를 `delta_time=0`으로 호출해 시간을 진행하지 않고 그리므로, 렌더링이 물리를 바꾸지 않는다. 실제로 렌더링하며 돌린 에피소드의 궤적 해시가 X1 기록과 같다([render.json](../results/render/20261127/isaac_111/render.json): `same_trajectory_as_recorded_run: true`). 두 카메라는 같은 방위각·고도·거리·세로 화각(MuJoCo free camera 규약)을 쓴다.

```powershell
<isaac-python> tools/isaac_entry.py render --index 111 --out results/logs/render_111 --azimuth 70 --elevation -22 --distance 1.35 --lookat-z 0.25
uv run python tools/render_traj.py results/traj/20261126/mujoco/traj_111.npz --lookat-mid --lookat-z 0.25 --distance 1.35 `
    --elevation -22 --azimuth 70 --size 960 720 --no-text --frames results/logs/mjr_mujoco
```

## X1 ablation — 보정 없이 돌렸다면

같은 200개 자세를 importer 출력 그대로(fixups 끔) Isaac에서 돌렸다.

| | MuJoCo | Isaac, 보정 없음 |
| :--- | ---: | ---: |
| 성공 | 194/200 | **0/200** (전부 `not_lifted`) |
| 끝 손가락 간격 p50 | 49.9 mm | 80.0 mm (닫히지 않음) |
| TCP 오차 at lift p50 | 9.32 mm | 3.05 mm |

그리퍼 servo가 변환되지 않아 손가락이 열린 채로 남는다. 동시에 팔은 강성이 57배라 MuJoCo보다 추종 오차가 3배 작게 나온다. 변환 결과를 검사하지 않고 비교했다면 이렇게 됐을 것이다.
- 그리퍼 문제는 "Isaac에서 파지가 안 된다"는 엉뚱한 결론으로 이어진다.
- 그리퍼만 고쳤다면 "Isaac 팔이 훨씬 정확하다"는 잘못된 결론이 남는다.

![MuJoCo, Isaac after fix-ups, Isaac as converted](media/x1_nofix_111.gif)

자세 #111, 세 궤적 모두 MuJoCo 렌더러로 그렸다. 오른쪽(보정 없음)은 손가락이 닫히지 않아 큐브가 바닥에 남는다. 보정 없음 궤적은 Isaac에서 렌더링하며 다시 실행해 얻었고, 궤적 해시가 ablation 기록과 같다([render.json](../results/render/20261127/isaac_111_nofix/render.json)). 같은 장면의 Isaac RTX 화면은 [데모 영상](media/xsim_grasp_bench_demo.mp4)에 있다.

## X2 — 어디서 갈라지나 (마찰 × 질량)

**방법.** 마찰 {0.5, 1.0, 1.5} × 큐브 질량 {0.05, 0.1, 0.2, 0.4 kg} 격자를 쓴다. 칸마다 같은 자세 20개(seed 1)로 성공률을 잰다. 마찰은 로봇, 바닥, 큐브 모든 접촉면에 같은 값을 준다. MuJoCo는 두 면의 마찰을 최댓값으로 결합하고 PhysX는 평균으로 결합하므로, 모든 면을 같게 두어야 두 규칙이 같은 값을 낸다.

![X2](../results/x2/20261126/x2_grid.png)

| 마찰 \ 질량 | 0.05 | 0.1 | 0.2 | 0.4 |
| :--- | :---: | :---: | :---: | :---: |
| 0.5 | 1.00 / 1.00 | 0.65 / **0.90** | 0 / 0 | 0 / 0 |
| 1.0 | 1.00 / 1.00 | 0.95 / 1.00 | 0.20 / **1.00** | 0 / 0 |
| 1.5 | 1.00 / 1.00 | 1.00 / 1.00 | 0.80 / **1.00** | 0 / 0 |

(MuJoCo / Isaac 성공률)

Menagerie 그리퍼의 쥐는 힘은 손가락당 약 1.25 N이다(kp 50 N/m × 25 mm). 두 패드의 최대 마찰력은 2μ × 1.25 N이고, 이 값을 큐브 무게로 나눈 것을 "파지 여유"라고 하자.
- 여유가 1보다 작으면 두 시뮬레이터 모두 실패한다. 0.4 kg 전부와 μ 0.5 × 0.2 kg이 여기에 해당한다.
- 여유가 2.5 이상이면 둘 다 성공한다. 0.05 kg이 여기에 해당한다.
- **갈라지는 곳은 그 사이의 경계 구간**(여유 1.3–1.9)이다. 이 구간에서 MuJoCo는 soft contact로 큐브가 손 안에서 미끄러지거나 돌아가 실패하고, PhysX는 붙잡는다.
- 즉 "물리적으로 분명한" 조건에서는 두 시뮬레이터가 일치하고, 마찰 여유가 작은 조건일수록 접촉 모델 선택이 결과를 좌우한다.

## R1 — 결정론

| | 조건 | 결과 |
| :--- | :--- | :--- |
| MuJoCo | 자세 20개 × 3회, 각 회차마다 백엔드 새로 생성 | 궤적 해시 일치 |
| Isaac | 같음 | 궤적 해시 일치 |
| Isaac 에피소드 독립성 | 자세 #3, #6을 전체 순서 안에서 돌린 결과 vs 단독으로 돌린 결과 | 일치 |

처음에는 Isaac 백엔드가 관절과 큐브 상태만 덮어써서 에피소드를 리셋했다. 그러자 같은 자세라도 앞에서 무엇을 돌렸는지에 따라 궤적이 조금씩 달라졌다(손 안 변위 0.586 vs 0.575 mm). PhysX 내부 상태(접촉 캐시, warm start)가 남기 때문이다. 지금은 에피소드마다 timeline stop/play로 PhysX 장면을 새로 만들고, 그 뒤로는 해시가 일치한다.

### 기기를 바꾸면 (MuJoCo, CI)

GitHub Actions에서 같은 R1(자세 20개, seed 0)을 push마다 돌리고, 로컬 기준 실행(`results/r1/20261126/mujoco`)과 에피소드 단위로 비교한다. 에피소드마다 해시 세 개를 남긴다.

- `plan_sha256`: 명령 계획
- `init_sha256`: reset 직후 상태
- `traj_sha256`: 궤적

manifest에는 CPU, NumPy SIMD dispatch, OpenBLAS가 고른 커널 세트를 기록한다. 아래는 CI 8회 실행에서 관찰한 결과다. 러너 CPU는 실행마다 바뀌었다.

| OS | CPU | OpenBLAS 커널 | NumPy dispatch | run digest | 기준과 같은 계획 | 기준과 같은 궤적 |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| Windows 11 (기준) | AMD Ryzen AI 7 350 | SkylakeX | X86_V3 | `f011600b` | - | - |
| Windows Server 2025 | Intel Xeon Platinum 8573C, AMD EPYC 9V45, 9V74 | SkylakeX | X86_V3 | `f011600b` | 20/20 | 20/20 |
| Windows, Haswell 커널 강제 | 로컬, EPYC 9V74 | Haswell | X86_V3 | `ae4fa17a` | 0/20 | 0/20 |
| Ubuntu | AMD EPYC 7763 (AVX-512 없음) | (기록 전) | X86_V3 | `2fc86521` | 0/20 | 0/20 |
| Ubuntu | AMD EPYC 9V45, 9V74 | SkylakeX | X86_V4, AVX512_ICL | `2f06363a` | 0/20 | 0/20 |
| Ubuntu, NumPy AVX-512 끔 | AMD EPYC 9V45, 9V74 | SkylakeX | X86_V3 | `e8f48d22` | 0/20 | 0/20 |
| Ubuntu, Haswell 강제 + AVX-512 끔 | AMD EPYC 9V45 | Haswell | X86_V3 | `2fc86521` | 0/20 | 0/20 |
| Ubuntu, 기준 계획 재생 | AMD EPYC 7763, 9V45, 9V74 | - | - | `f9c13420` | 20/20 | 0/20 |
| Windows, 기준 계획 재생 | Intel Xeon 8573C, AMD EPYC 9V45, 9V74 | - | - | `f011600b` | 20/20 | 20/20 |

OpenBLAS 커널은 마지막 실행부터 기록했다. 그 전 실행의 값은 해시가 같다는 점에서 추정한 것이다. reset 직후 상태는 기록한 모든 실행에서 20/20 같았다. 판정은 모든 실행에서 20/20 같았다. 지표 차이는 최대 9.7e-12였다(손 안 회전, deg).

- **같은 기기에서 반복하면 항상 비트 단위로 같다.** CI의 각 R1 단계가 2회 반복으로 이를 강제한다.
- **같은 OS 안에서 비트를 정하는 것은 CPU 자체가 아니라 소프트웨어가 고르는 커널이다.** 하나는 OpenBLAS가 CPU를 보고 고르는 커널 세트다(AVX-512가 있으면 SkylakeX, 없으면 Haswell). 다른 하나는 Linux에서만 쓰는 NumPy AVX-512 dispatch로, 계획 20개 중 4개를 바꿨다. Ubuntu EPYC 9V45에서 두 가지를 7763과 같게 강제하자 7763의 해시가 비트 단위로 재현됐다. Windows CPU 4종이 일치한 것도 넷 다 AVX-512 CPU라서 SkylakeX 커널을 골랐기 때문으로 보인다(기록한 2종은 SkylakeX). Haswell을 강제하면 로컬과 CI가 함께 다른 해시로 옮겨 간다.
- **OS가 다르면 맞출 수 없다.** 커널 설정을 같게 해도 계획이 다르다(Haswell 강제 시 Linux ≠ Windows). 계획을 비트 단위로 같게 재생해도 궤적이 다르다. MuJoCo 3.12.0의 Linux 빌드와 Windows 빌드가 같은 입력에서 다른 비트를 낸다. 다만 Linux 빌드의 결과는 CPU 3종에서 같았다.
- **어느 경우에도 판정은 같고, 지표 차이는 1e-11 이하다.**

그래서 비트 해시는 회귀 기준으로 쓰되, OS·wheel·BLAS 커널·NumPy dispatch가 같을 때로 한정한다. 기기 사이에서는 판정 일치와 지표 허용오차(1e-6)로 비교한다. CI의 `cross-os` 작업([`tools/ci_cross_os.py`](../tools/ci_cross_os.py))이 이 규칙으로 판정한다. 남은 원인(OS 간 계획 차이가 libm인지 컴파일러인지)은 확인하지 않았다. Isaac 쪽은 기기 하나에서만 돌렸다.

## 출처 기록

- 각 manifest의 `git.commit`은 실행이 **끝난 시점**의 HEAD다. `code_dirty`는 `src`, `tools`, 고정 자산, `pyproject.toml`, `uv.lock` 중 커밋되지 않은 변경이 있었는지를 나타낸다. 결과 파일의 변경은 세지 않는다.
- X1·X2는 실행 **시작 시점**의 상태도 `git_at_start`로 남긴다. `a581f40`부터 적용했다.
- 예외 한 건: X1 Isaac(`a8b8c9f`)은 `code_dirty=True`로 기록되어 있다.
  - 실행 중에 `experiments/x2.py`에 X2 집계 항목을 추가했고, 그 변경이 끝날 때까지 커밋되지 않았기 때문이다.
  - X1이 쓰는 코드(제어기, 백엔드, 지표)는 `a8b8c9f`와 같다.
  - 50분짜리 실행이라 다시 돌리지 않았다.

## 속도 (참고)

단일 환경 기준이며, 측정 중 같은 PC에서 다른 실험도 함께 돌았다.
- MuJoCo: 약 21,000 physics steps/s (에피소드당 0.14 s)
- Isaac Sim (PhysX CPU): 약 210 steps/s (에피소드당 14.6 s)
- 두 값 모두 Python 제어 루프를 포함한다.

---

## v2.0 확장 실험 (V1 · V2 · M1 · C1 · SDG)

### V1 — 카메라·깊이 역투영 교차 감사

공통 `CameraSpec` (`640×480`, `fovy=45°`, `eye=(0.85, 0, 0.72)`, `lookat=(0.50, 0, 0.03)`)으로 MuJoCo `Renderer`와 Isaac Sim Replicator(`distance_to_image_plane` + `instance_id_segmentation`)에서 깊이 영상을 추출하고, 상단면 필터링(`z >= z_top - 8 mm`) + 2D OBB로 3D 포즈를 추정해 Ground-Truth와 비교했다.

| 측정 | MuJoCo (`n=20`) | Isaac Sim (`n=10`) | 교차 비교 (`n=10`) |
| :--- | ---: | ---: | ---: |
| 위치 오차 p50 (max) | 0.270 mm (0.538 mm) | 0.054 mm (0.096 mm) | **0.147 mm** |
| Yaw 오차 p50 | 0.202° | 0.118° | **0.000°** |

초기 Isaac Sim 검증에서는 USD 카메라 기본 `clippingRange=(1.0, 1e6)` 때문에 ~0.77 m 거리의 큐브가 클리핑(`0/10`)되는 결함을 발견했고, `0.05 m`로 보정 및 `xsim.grasp.auditor` v2 감사 규칙에 편입했다.

### V2 — 비전 기반 파지 & 민감도

Oracle `cube_pose`를 차단하고 V1 추정 포즈만으로 `plan_grasp`를 실행했다.
- **클린 비전:** MuJoCo **96/100 (96.0%, 95% CI 0.902–0.984, `vision_xy_err p50 0.12 mm`)**, Isaac Sim **20/20 (100%, 95% CI 0.839–1.000, `vision_xy_err p50 0.06 mm`)**.
- **노이즈/캘리브레이션 스윕 (`4 × 5` 격자, 셀당 `n=20`):** 깊이 가우시안 노이즈 `σ ∈ {0, 1, 2, 5} mm`(+2% 드롭아웃) × Hand-Eye 바이어스 `{0, 2, 5, 10, 15} mm`에서 `19–20/20` 유지(80 mm 그리퍼 개구 여유가 50 mm 큐브 기준 ±15 mm까지 수동 정렬을 흡수).

![V2 noise sensitivity](../results/v2/v2_noise_sensitivity.png)

### M1 — 다중객체 Pick-and-Place & 충돌 회피

3종 물체(Cube `5 cm`, Cylinder `r=2.5, h=7 cm`, Box `4×7×5 cm`)를 `0.16 m` 높이 중앙 분리벽 너머 목표 지점(`(0.50, 0.17)`)으로 이송했다(`n=15`/형상 MuJoCo, `n=3`/형상 Isaac Sim).
- **직선 IK 기준선 (`use_rrt=False`):** MuJoCo **0/45 (충돌 45/45, 100% 장애물 충돌)**.
- **수직 자세 제약 BiRRT + 단축 스무딩 (`use_rrt=True`):** `open` 직전까지 물체를 TCP 내 유지(`held_before_open`) 및 정립 배치까지 엄격 검증한 결과, MuJoCo **40/45 (`held_before_open` 43/45 = 95.6%, 충돌 0/45)** — Cube `14/15` (`place_err p50 11.90 mm`), Cylinder `15/15` (`9.11 mm`), Box `11/15` (`17.22 mm`, `tipped_over` 3건·`dropped_in_transit` 1건). Isaac Sim 6.2 교차 검증 **9/9 (100%, Cube 3/3 · Cylinder 3/3 · Box 3/3, 충돌 0/9)**.
- **X2 경계 구간 오픈루프 vs 접촉 폐루프 제어 (`n=20`):** `μ=0.5, 0.1 kg`에서 `13/20 (0.65) → 14/20 (0.70)`, 슬립 p50 `19.04 → 18.34 mm` (`max_contact p50 2.85 N`); `μ=1.0, 0.2 kg`는 물리적 파지력 평형 한계(`~2.5 N` vs `1.96 N`)로 양쪽 모두 `4/20`.

![M1 results](../results/m1/m1_pick_place.png)

### C1 — Python vs C++20 DLS-IK 지연 벤치마크

동일 1,000개 무작위 자세에 대한 DLS-IK 수렴(`1000/1000` 일치) 속도 비교([`tools/bench_c1.py`](../tools/bench_c1.py), `ros2/xsim_grasp_cpp/src/benchmark_ik.cpp`):
- **Python (NumPy):** `p50 10,629.3 µs`, `mean 11,561.2 µs`, `p95 21,278.4 µs`, `86.5 Hz`
- **C++20 (`xsim_grasp_cpp`):** `p50 13.74 µs`, `mean 19.72 µs`, `p95 25.51 µs`, `50,714.3 Hz` (**`773.5×` p50 가속**)

![C1 latency comparison](../results/c1/cpp_vs_python_latency.png)
