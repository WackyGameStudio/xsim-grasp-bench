# Cross-Sim Grasp Bench

> Same robot asset, same controller, same timestep — MuJoCo vs Isaac Sim, measured headless over N trials

공개 로봇팔(MuJoCo Menagerie Franka Panda)의 파지 작업을 **같은 자산·같은 제어기·같은 시간 간격**으로 MuJoCo와 Isaac Sim에서 반복하고, 두 시뮬레이터가 어디서 다른 판정을 내리는지 수치로 보여 주는 검증 벤치입니다. (개발 중)

## 진행 상황

| 단계 | 내용 | 상태 |
| :--- | :--- | :--- |
| G-C0 | MJCF → USD 변환 스파이크: 변환기 보정 항목 4개 발견 | ✅ [docs/mjcf_import_spike.md](docs/mjcf_import_spike.md) |
| K1 | 운동학 교차 검증: MJCF에서 직접 만든 NumPy FK vs MuJoCo | ✅ MuJoCo 열 (아래) · Isaac 열 예정 |
| K2 | IK 도달률 맵 | 예정 |
| A1 | 자산 일치 검사 (MJCF vs USD vs PhysX 런타임, 보정 전/후) | 예정 |
| X1 | 무작위 물체 자세 N회 파지: 성공률·오차 분포·쌍대 비교 | 예정 |
| R1 | 결정론 (같은 seed → 같은 결과) | 예정 |

## K1 — 운동학 교차 검증 (MuJoCo 열)

MJCF 형식 규칙만으로 짠 NumPy FK를 MuJoCo 컴파일 모델과 비교했다. 조건은 관절 한계 안의 균일 무작위 자세 1,000개, seed 0. 결과는 [results/k1/20261126](results/k1/20261126/summary.json)에 있다.

| 지표 (링크 11개 전체) | 최대 | p99 |
| :--- | ---: | ---: |
| 링크 원점 위치 오차 | 1.6e-15 m | 1.1e-15 m |
| 링크 자세 오차 | 1.5e-15 rad | 1.1e-15 rad |
| TCP 위치 오차 | 1.7e-15 m | 1.4e-15 m |
| TCP 기하 Jacobian 성분 차이 (vs `mj_jac`) | 4.9e-15 | 3.9e-15 |

오차가 부동소수점 반올림 수준이다. 이 운동학 층을 시뮬레이터와 무관한 기준으로 쓸 수 있다는 뜻이다. TCP는 flange(`hand` 원점)에서 z로 103.4 mm 떨어진 점이다.

## 구조

```
assets/franka_emika_panda/   Menagerie 고정 커밋 사본 (Apache-2.0, SOURCE.md)
src/xsim_bench/
  kinematics/   MJCF 리더(기본 클래스 해석 포함), FK, 기하 Jacobian — numpy만 사용
  experiments/  K1, ... (results/<exp>/<tag>/manifest.json + summary.json)
  spatial.py    회전 유틸 (quaternion w,x,y,z)
  robot.py      Panda 정의 (관절, TCP, home)
  manifest.py   결과 출처 기록 (git, 자산 SHA-256, 버전)
tests/          pytest
docs/           설계·실험 기록
```

설계 원칙:
- **제어·운동학은 시뮬레이터 밖 공통 Python (numpy만 의존).** 차이의 원인을 물리·자산·구동 모델로 좁히기 위해서다. 같은 코드가 Isaac Sim의 Python 안에서도 돈다.
- **자산 원본은 하나(MJCF).** Isaac Sim은 MJCF importer로 변환한 USD를 쓰고, 변환 손실은 A1이 측정한다.
- **정답이 없는 비교는 "누가 맞나"가 아니라 불일치와 민감도로 서술한다.** 해석적 정답이 있는 층은 운동학(K1)뿐이다.

## 실행

```powershell
uv sync
uv run pytest
uv run python -m xsim_bench.experiments.k1 --n 1000 --seed 0
```

## 버전

| 항목 | 버전 |
| :--- | :--- |
| Python | 3.12 |
| MuJoCo | 3.12.0 |
| Isaac Sim | 6.2.0 (MJCF importer 3.13.0) — 별도 환경 |
| 로봇 모델 | MuJoCo Menagerie `franka_emika_panda` @ `eea4c74` |

## 한계

- 시뮬레이터 간 비교(sim-to-sim)이며 실물 로봇 검증은 없다.
- 수치는 Menagerie 모델 기준이고, 실물 Franka와의 일치는 다루지 않는다.
- Isaac Sim은 8GB GPU 노트북에서 소형 씬만 실행한다 (공식 최소 사양 16GB 미달).

## 라이선스

- `assets/franka_emika_panda/`: Apache License 2.0 (MuJoCo Menagerie, [SOURCE.md](assets/franka_emika_panda/SOURCE.md))
