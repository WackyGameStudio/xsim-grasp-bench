"""MuJoCo backend: Menagerie scene.xml (Panda + floor) plus a free cube added with MjSpec."""

from __future__ import annotations

import numpy as np

from ..robot import ARM_JOINTS, FINGER_JOINTS, PANDA_SCENE
from ..task import TaskSpec
from .base import SimState

# Panda gripper actuator (Menagerie): tendon "split" = 0.5 * (finger1 + finger2), force = g*ctrl - 100*L - 10*dL,
# g = 0.01568627451, ctrl in [0, 255]. Equilibrium opening L = g * ctrl / 100 per finger.
_GRIPPER_GAIN = 0.01568627451
_GRIPPER_KP = 100.0


def finger_to_ctrl(width: float) -> float:
    return float(np.clip(width * _GRIPPER_KP / _GRIPPER_GAIN, 0.0, 255.0))


class MujocoBackend:
    name = "mujoco"

    def __init__(self, spec: TaskSpec):
        import mujoco

        self._mj = mujoco
        self.spec = spec
        s = mujoco.MjSpec.from_file(str(PANDA_SCENE))
        s.option.timestep = spec.physics_dt
        h = spec.cube_half
        body = s.worldbody.add_body(name="cube", pos=[0.5, 0.0, h])
        body.add_freejoint(name="cube_free")
        body.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h], mass=spec.cube_mass,
                      friction=[spec.friction, 0.005, 0.0001], rgba=[0.85, 0.3, 0.2, 1.0])
        self.m = s.compile()
        # MuJoCo combines the friction of two touching geoms by taking the max, PhysX averages them by default.
        # Giving every geom (fingers, hand, floor, cube) the same sliding friction makes both rules give spec.friction.
        self.m.geom_friction[:, 0] = spec.friction
        self.d = mujoco.MjData(self.m)
        m = self.m
        self._q_adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in ARM_JOINTS + FINGER_JOINTS])
        self._cube_adr = int(m.jnt_qposadr[m.joint("cube_free").id])
        self._act_arm = np.array([m.actuator(f"actuator{i}").id for i in range(1, 8)])
        self._act_grip = m.actuator("actuator8").id
        self.substeps = int(round(spec.control_dt / spec.physics_dt))

    def reset(self, cube_pose, q0) -> None:
        mj, m, d = self._mj, self.m, self.d
        mj.mj_resetData(m, d)
        x, y, yaw = (float(v) for v in cube_pose)
        d.qpos[self._q_adr] = q0
        d.qpos[self._cube_adr:self._cube_adr + 7] = [x, y, self.spec.cube_half,
                                                     np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self._apply(q0)
        mj.mj_forward(m, d)

    def _apply(self, q_target) -> None:
        self.d.ctrl[self._act_arm] = q_target[:7]
        # The tendon drives both fingers together; use their mean as the opening target.
        self.d.ctrl[self._act_grip] = finger_to_ctrl(0.5 * (q_target[7] + q_target[8]))

    def step(self, q_target) -> None:
        self._apply(np.asarray(q_target, dtype=float))
        for _ in range(self.substeps):
            self._mj.mj_step(self.m, self.d)

    def diverged(self) -> bool:
        """MuJoCo resets mjData to qpos0 by itself when the simulation blows up (bad qacc / NaN); the state then looks
        finite, so the episode runner has to ask. Counts accumulate since the last mj_resetData."""
        w = self._mj.mjtWarning
        return any(self.d.warning[k].number > 0 for k in (w.mjWARN_BADQACC, w.mjWARN_BADQVEL, w.mjWARN_BADQPOS))

    def state(self) -> SimState:
        d, a = self.d, self._cube_adr
        return SimState(q=d.qpos[self._q_adr].copy(), cube_pos=d.qpos[a:a + 3].copy(),
                        cube_quat=d.qpos[a + 3:a + 7].copy())

    def versions(self) -> dict:
        return {"mujoco": self._mj.__version__}

    def settings(self) -> dict:
        o = self.m.opt
        return {
            "timestep": float(o.timestep),
            "integrator": int(o.integrator),
            "cone": int(o.cone),
            "solver": int(o.solver),
            "iterations": int(o.iterations),
            "substeps": self.substeps,
            "friction": {"sliding_all_geoms": self.spec.friction, "torsional": 0.005, "rolling": 0.0001,
                         "combine": "max (MuJoCo); every geom set to the same value"},
            "gripper": "Menagerie tendon actuator (kp 100 N/m on mean opening, kd 10)",
            "arm": "Menagerie position actuators (kp 4500/3500/2000, kd = kp/10)",
        }
