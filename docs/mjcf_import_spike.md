# G-C0 — Menagerie Panda MJCF → Isaac Sim USD (PhysX) 변환 스파이크

> 2026-11-26. 스크립트: [tools/spike_gc0/](../tools/spike_gc0/)

## 결론

Isaac Sim MJCF importer로 변환한 Panda는 headless PhysX에서 정상 로드된다 (9 DOF, 고정 베이스). 질량·관성·관절 한계는 정확히 옮겨지지만, **구동 관련 4개 항목은 보정이 필요하다.** 보정하지 않으면 PhysX 쪽 팔이 MuJoCo보다 57배 딱딱해진다. 그러면 교차 비교가 시뮬레이터 차이 대신 변환 오류를 재게 된다.

## 환경

| 항목 | 값 |
| :--- | :--- |
| 모델 | MuJoCo Menagerie `franka_emika_panda/panda.xml` @ `eea4c74` |
| Isaac Sim | 6.2.0, `isaacsim.asset.importer.mjcf` 3.13.0 (mujoco-usd-converter 0.6.1) |
| MuJoCo | 3.12.0 |
| 설정 | importer 기본값 + `import_scene=False`. 물리 dt 2 ms, PhysX CPU, 중력 on |
| 하드웨어 | RTX 5060 Laptop 8GB, Windows 11 |

## 출력 구조

- `panda.usda`에 variant set `Physics` = {`mujoco`, `none`, `physics`, `physx`}가 있고 **기본 선택이 없다.** 로드할 때 `Physics=physx`를 명시해야 한다.
- drive 게인·관절 한계는 `physics.usda`(UsdPhysics)에 있다. `physx.usda`는 그 위에 `PhysxJointAPI`만 더한다. MuJoCo 전용 액추에이터·텐던은 `mujoco.usda`에만 있다.

## 정적 비교

| 항목 | 결과 |
| :--- | :--- |
| 링크 11개 질량·COM·주관성 모멘트 | 일치 (차이 0) |
| 관절 한계 9개 | 일치 |
| 팔 drive 최대 토크 | 일치 (87 / 12 N·m) |
| 베이스 | 월드 → `link0` 고정 joint |

## 보정이 필요한 항목

| # | 항목 | MuJoCo | 변환 후 PhysX 런타임 | 원인 | 보정 |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | **팔 drive 게인 단위** | kp 4500, kd 450 (N·m/rad, joint1) | **257,831 / 25,783 N·m/rad (×180/π)** | 변환 유틸이 MuJoCo kp를 USD 각도 drive 필드에 단위 변환 없이 기록. UsdPhysics 각도 drive 게인은 degree 기준 | USD 값 × π/180 → 런타임 판독 4500 / 450 |
| 2 | armature | 0.1 | 0.0 | 변환기는 `newton:armature`를 쓰고, PhysX 변환 단계는 `mjc:armature`를 찾음 (추정) | `physxJoint:armature = 0.1` → 런타임 0.1 |
| 3 | 수동 관절 감쇠 | 1.0 | 대응 없음 | PhysX 관절에 별도 수동 감쇠 필드가 없음 (`newton:damping`만 기록됨) | 기록만 함 (drive 감쇠 200~450에 비해 작음) |
| 4 | 그리퍼 구동 | 텐던 `split`에 연결된 액추에이터 | **누락** (손가락 drive 강성 0, 고정 텐던 0개) | 텐던 대상 액추에이터는 PhysX drive로 변환되지 않음 | 손가락별 PD: kp 50 N/m, kd 5 N·s/m, 최대 50 N |

- 4번 PD 값은 원본 텐던 구동에서 유도했다. 텐던 구동은 길이 L = 0.5·q1 + 0.5·q2에 대해 kp 100, kd 10이고, 이를 계수 0.5로 두 손가락에 나눴다.
- **손가락 mimic은 PhysX에서 동작한다.** finger_joint2만 구동하면 finger_joint1이 같이 움직인다 (0.5 s 뒤 1.326e-7 m vs 1.322e-7 m). 변환기가 쓰는 `NewtonMimicAPI`를 PhysX 런타임이 읽는 것으로 보인다.

## 동적 시험 (팔만, 접촉 없음, dt 2 ms)

| 시험 (1 s) | MuJoCo | PhysX 보정 전 | PhysX 보정 후 |
| :--- | :--- | :--- | :--- |
| home 자세 유지, 팔 최대 처짐 | 6.58 mrad | 0.63 mrad | **6.80 mrad** (+3.3%) |
| joint4 +0.3 rad 계단, joint2 잔류 오차 | 6.12 mrad | — | 6.34 mrad |
| 같은 시험, joint4 잔류 오차 | −5.74 mrad | — | −5.75 mrad |
| 속도 (Python 루프 포함) | 147,623 steps/s | 784 steps/s | 334 steps/s |

보정 후 PhysX의 처짐·잔류 오차는 MuJoCo와 0.2 mrad 이내로 맞는다. PhysX 속도는 실행마다 크게 달라서 대략적인 값으로만 본다.

## 이 벤치에 반영한 것

1. 변환 직후 1·2·4번을 적용하는 **보정 레이어**를 두고, 3번은 손실 목록에 기록한다.
2. A1 검사는 MJCF, 변환 USD, PhysX 런타임 판독(`get_dof_gains`, `get_dof_armatures`)을 보정 전/후로 모두 비교한다.
3. 로드할 때 `Physics=physx` variant를 명시한다.
4. 그리퍼 구동 방식 차이(MuJoCo는 텐던 + equality, PhysX는 손가락별 PD + mimic)는 A1의 "구동 모델 차이"로 기록한다.

## 재현

Isaac Sim 6.2 Python 환경에서 실행한다 (`OMNI_KIT_ACCEPT_EULA=YES` 필요).

```powershell
$env:OMNI_KIT_ACCEPT_EULA = "YES"
<isaac-python> tools/spike_gc0/gc0_convert.py assets/franka_emika_panda/panda.xml <out_dir> <out_dir>/report_convert.json
<isaac-python> tools/spike_gc0/gc0_dynamics.py <out_dir>/panda/panda.usda <out_dir>/report_dynamics.json
<isaac-python> tools/spike_gc0/gc0_dynamics_fixed.py <out_dir>/panda/panda.usda <out_dir>/report_dynamics_fixed.json
python tools/spike_gc0/gc0_mujoco_ref.py assets/franka_emika_panda/panda.xml <out_dir>/report_mujoco_ref.json
```
