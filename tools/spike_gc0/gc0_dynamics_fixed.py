"""G-C0 spike: load converted Panda USD (physx variant) headless, check DOFs, drives, gripper, mimic, speed.

Usage: python gc0_dynamics.py <usd_path> <report_json>
"""
import json
import sys
import time
import traceback

usd_path, report_path = sys.argv[1], sys.argv[2]
rep = {"usd": usd_path, "dt": 0.002, "device": "cpu"}

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402


def arr(x):
    return np.asarray(x.numpy() if hasattr(x, "numpy") else x).reshape(-1)


def step(n):
    t = time.perf_counter()
    for _ in range(n):
        if hasattr(SimulationManager, "step"):
            SimulationManager.step()
        else:
            app.update()
    return time.perf_counter() - t


try:
    stage_utils.create_new_stage()
    SimulationManager.setup_simulation(dt=0.002, device="cpu")
    stage_utils.add_reference_to_stage(usd_path=usd_path, path="/World/panda", variants=[("Physics", "physx")])
    import math
    from pxr import UsdPhysics, Sdf
    stg = stage_utils.get_current_stage()
    fixed = []
    for p in stg.Traverse():
        if p.IsA(UsdPhysics.RevoluteJoint):
            drv = UsdPhysics.DriveAPI(p, "angular")
            k0, d0 = drv.GetStiffnessAttr().Get(), drv.GetDampingAttr().Get()
            drv.GetStiffnessAttr().Set(k0 * math.pi / 180.0)
            drv.GetDampingAttr().Set(d0 * math.pi / 180.0)
            p.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(0.1)
            fixed.append([p.GetName(), k0, d0])
        elif p.IsA(UsdPhysics.PrismaticJoint):
            p.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(0.1)
    rep["fixup_applied"] = fixed
    art = Articulation("/World/panda")
    app.update()
    omni.timeline.get_timeline_interface().play()
    app.update()
    rep["physics_engine"] = SimulationManager.get_active_physics_engine()
    rep["physics_dt"] = SimulationManager.get_physics_dt()
    rep["num_dofs"] = art.num_dofs
    rep["dof_names"] = art.dof_names
    rep["num_fixed_tendons"] = art.num_fixed_tendons
    k, d = art.get_dof_gains()
    lo, hi = art.get_dof_limits()
    rep["stiffness"] = arr(k).tolist()
    rep["damping"] = arr(d).tolist()
    rep["armature"] = arr(art.get_dof_armatures()).tolist()
    rep["max_effort"] = arr(art.get_dof_max_efforts()).tolist()
    rep["limits_lo"] = arr(lo).tolist()
    rep["limits_hi"] = arr(hi).tolist()
    rep["drive_types"] = art.get_dof_drive_types()

    home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853, 0.04, 0.04])
    art.set_dof_positions(home)
    art.set_dof_position_targets(home)
    wall = step(500)
    q = arr(art.get_dof_positions())
    rep["hold_home_1s"] = {
        "arm_max_abs_err_rad": float(np.max(np.abs(q[:7] - home[:7]))),
        "fingers": q[7:9].tolist(),
        "wall_s_500_steps": round(wall, 3),
        "steps_per_s": round(500 / wall, 1),
    }

    # Mimic check: drive only finger_joint2, leave finger_joint1 undriven.
    k_arr = arr(k).copy()
    d_arr = arr(d).copy()
    k_arr[7], d_arr[7] = 0.0, 0.0
    k_arr[8], d_arr[8] = 50.0, 5.0
    art.set_dof_gains(stiffnesses=k_arr, dampings=d_arr)
    eff = arr(art.get_dof_max_efforts()).copy()
    eff[7:9] = 50.0
    art.set_dof_max_efforts(eff)
    art.set_dof_position_targets(np.concatenate([home[:7], [0.04, 0.0]]))
    step(250)
    q = arr(art.get_dof_positions())
    rep["mimic_check_finger2_only_0.5s"] = {"finger1": float(q[7]), "finger2": float(q[8])}

    # Fallback mapping: per-finger PD (kp=50 N/m, kd=5 N*s/m, max 50 N) from tendon actuator8.
    k_arr[7], d_arr[7] = 50.0, 5.0
    art.set_dof_gains(stiffnesses=k_arr, dampings=d_arr)
    art.set_dof_position_targets(np.concatenate([home[:7], [0.04, 0.04]]))
    step(250)
    q_open = arr(art.get_dof_positions())
    art.set_dof_position_targets(np.concatenate([home[:7], [0.0, 0.0]]))
    step(250)
    q_close = arr(art.get_dof_positions())
    rep["fallback_gripper_0.5s_each"] = {
        "open": q_open[7:9].tolist(),
        "close": q_close[7:9].tolist(),
        "asym_close_m": float(abs(q_close[7] - q_close[8])),
    }

    # Arm tracking: move joint4 by +0.3 rad, 1 s.
    tgt = np.concatenate([home[:7], [0.0, 0.0]])
    tgt[3] += 0.3
    art.set_dof_position_targets(tgt)
    step(500)
    q = arr(art.get_dof_positions())
    rep["arm_step_joint4_+0.3rad_1s"] = {"err_rad": (q[:7] - tgt[:7]).tolist()}
    rep["ok"] = True
except Exception:
    rep["error"] = traceback.format_exc()

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=1, default=str)
print("REPORT", report_path)
app.close()
