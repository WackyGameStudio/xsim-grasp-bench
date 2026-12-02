# Omniverse Kit Extension (`xsim.grasp.auditor`)

`exts/xsim.grasp.auditor` packages the A1 MJCF-to-USD audit and fixup pipeline into an Omniverse Kit Extension (`omni.ext.IExt` + `omni.ui.Window`).

## Capabilities
1. **Audit Stage (`audit_stage`)**: Inspects every `UsdPhysics.RevoluteJoint` / `PrismaticJoint` under a robot prim (e.g., `/World/panda`), comparing authored `stiffness`, `damping`, `maxForce`, and `physxJoint:armature` against values recomputed from the source MJCF (`expected_drives`).
2. **Apply MJCF Fixups (`apply_stage_fixups`)**: Overwrites mismatched drive gains (fixing the 57.3× `180/π` rad-to-degree importer error), adds `physxJoint:armature`, folds passive joint damping into drive damping, and authors per-finger drives for tendon-coupled grippers.

![Isaac Sim 6.2 Live Kit Extension audit before vs after fixups](images/kit_ext_audit_before_after.png)

## Structure
- `exts/xsim.grasp.auditor/config/extension.toml` — Kit manifest (`omni.usd`, `omni.ui`, module `xsim.grasp.auditor`)
- `exts/xsim.grasp.auditor/xsim/grasp/auditor/logic.py` — Stage auditor and fixup runner
- `exts/xsim.grasp.auditor/xsim/grasp/auditor/extension.py` — `XsimGraspAuditorExtension` (`omni.ui.Window`)
- `src/xsim_bench/isaac/audit_ext.py` — Headless Isaac Sim 6.2 verification entrypoint (`tools/isaac_entry.py audit_ext`)

## Verification
- Pure-Python unit checks (no Isaac Sim required): `uv run pytest tests/test_kit_extension.py`
- Live Isaac Sim 6.2 verification against converted Panda USD:
  ```powershell
  $env:OMNI_KIT_ACCEPT_EULA = "YES"
  <isaac-python> tools/isaac_entry.py audit_ext
  ```
  Recorded output: `results/ext/audit_ext_verify.json`.
