"""G-C0 spike: same hold/step tests in MuJoCo for reference. Usage: python gc0_mujoco_ref.py <mjcf> <report_json>"""
import json
import sys
import time

import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path(sys.argv[1])
m.opt.timestep = 0.002
d = mujoco.MjData(m)
home = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853, 0.04, 0.04])
d.qpos[:] = home
d.ctrl[:7] = home[:7]
d.ctrl[7] = 255
mujoco.mj_forward(m, d)
rep = {"mujoco": mujoco.__version__, "dt": m.opt.timestep, "integrator": int(m.opt.integrator)}
t = time.perf_counter()
for _ in range(500):
    mujoco.mj_step(m, d)
wall = time.perf_counter() - t
rep["hold_home_1s"] = {
    "arm_max_abs_err_rad": float(np.max(np.abs(d.qpos[:7] - home[:7]))),
    "fingers": d.qpos[7:9].tolist(),
    "steps_per_s": round(500 / wall, 1),
}
d.ctrl[7] = 0
for _ in range(250):
    mujoco.mj_step(m, d)
rep["gripper_close_0.5s"] = d.qpos[7:9].tolist()
tgt = home[:7].copy()
tgt[3] += 0.3
d.ctrl[:7] = tgt
for _ in range(500):
    mujoco.mj_step(m, d)
rep["arm_step_joint4_+0.3rad_1s"] = {"err_rad": (d.qpos[:7] - tgt).tolist()}
json.dump(rep, open(sys.argv[2], "w"), indent=1)
for k, v in rep.items():
    print(k, ":", v)
