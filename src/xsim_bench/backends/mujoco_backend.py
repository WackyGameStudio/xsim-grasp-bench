"""MuJoCo backend: Menagerie scene.xml (Panda + floor) plus a free cube added with MjSpec."""

from __future__ import annotations

import numpy as np

from ..perception.camera import (
    DEFAULT_CAMERA,
    CameraSpec,
    extrinsics_world_from_opt,
    intrinsics_matrix,
    mujoco_xyaxes,
)
from ..robot import ARM_JOINTS, FINGER_JOINTS, PANDA_SCENE
from ..task import PickPlaceSpec, TaskSpec
from .base import RgbdFrame, SimState

# Panda gripper actuator (Menagerie): tendon "split" = 0.5 * (finger1 + finger2), force = g*ctrl - 100*L - 10*dL,
# g = 0.01568627451, ctrl in [0, 255]. Equilibrium opening L = g * ctrl / 100 per finger.
_GRIPPER_GAIN = 0.01568627451
_GRIPPER_KP = 100.0


def finger_to_ctrl(width: float) -> float:
    return float(np.clip(width * _GRIPPER_KP / _GRIPPER_GAIN, 0.0, 255.0))


class MujocoBackend:
    name = "mujoco"

    def __init__(self, spec: TaskSpec | PickPlaceSpec):
        import mujoco

        self._mj = mujoco
        self.spec = spec
        s = mujoco.MjSpec.from_file(str(PANDA_SCENE))
        s.option.timestep = spec.physics_dt
        h = spec.cube_half
        body = s.worldbody.add_body(name="cube", pos=[0.5, 0.0, h])
        body.add_freejoint(name="cube_free")
        shape = getattr(spec, "object_shape", "cube")
        if shape == "cylinder":
            r, _, cyl_h = spec.object_dims
            body.add_geom(
                name="cube_geom",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[r, 0.5 * cyl_h, 0.0],
                mass=spec.cube_mass,
                friction=[spec.friction, 0.005, 0.0001],
                rgba=[0.2, 0.65, 0.85, 1.0],
            )
        elif shape == "box":
            sx, sy, sz = spec.object_dims
            body.add_geom(
                name="cube_geom",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.5 * sx, 0.5 * sy, 0.5 * sz],
                mass=spec.cube_mass,
                friction=[spec.friction, 0.005, 0.0001],
                rgba=[0.25, 0.78, 0.45, 1.0],
            )
        else:
            body.add_geom(name="cube_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[h, h, h], mass=spec.cube_mass,
                          friction=[spec.friction, 0.005, 0.0001], rgba=[0.85, 0.3, 0.2, 1.0])

        obs = getattr(spec, "obstacle", None)
        if obs is not None:
            ob_body = s.worldbody.add_body(name="obstacle", pos=list(obs.center))
            ob_body.add_geom(
                name="obstacle_geom",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=list(obs.half_extents),
                rgba=[0.55, 0.55, 0.60, 1.0],
            )

        self._cam_spec = DEFAULT_CAMERA
        s.worldbody.add_camera(
            name=self._cam_spec.name,
            pos=list(self._cam_spec.eye),
            xyaxes=mujoco_xyaxes(self._cam_spec).tolist(),
            fovy=self._cam_spec.fovy_deg,
        )
        self.m = s.compile()
        # MuJoCo combines the friction of two touching geoms by taking the max, PhysX averages them by default.
        # Giving every geom (fingers, hand, floor, cube) the same sliding friction makes both rules give spec.friction.
        self.m.geom_friction[:, 0] = spec.friction
        self.d = mujoco.MjData(self.m)
        m = self.m
        self._q_adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in ARM_JOINTS + FINGER_JOINTS])
        self._dq_adr = np.array([m.jnt_dofadr[m.joint(n).id] for n in ARM_JOINTS + FINGER_JOINTS])
        self._cube_adr = int(m.jnt_qposadr[m.joint("cube_free").id])
        self._cube_geom_id = int(m.geom("cube_geom").id)
        self._obstacle_geom_id = int(m.geom("obstacle_geom").id) if obs is not None else None
        left_body = int(m.body("left_finger").id)
        right_body = int(m.body("right_finger").id)
        self._left_finger_geoms = set(np.flatnonzero(m.geom_bodyid == left_body).tolist())
        self._right_finger_geoms = set(np.flatnonzero(m.geom_bodyid == right_body).tolist())
        self._robot_geoms = {
            gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) > 0 and gid != self._cube_geom_id
            and gid != self._obstacle_geom_id
        }
        self._act_arm = np.array([m.actuator(f"actuator{i}").id for i in range(1, 8)])
        self._act_grip = m.actuator("actuator8").id
        self.substeps = int(round(spec.control_dt / spec.physics_dt))
        self._renderer = None
        self._renderer_size = None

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

    def obstacle_hit(self) -> bool:
        if self._obstacle_geom_id is None:
            return False
        for i in range(int(self.d.ncon)):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 == self._obstacle_geom_id and (g2 in self._robot_geoms or g2 == self._cube_geom_id):
                return True
            if g2 == self._obstacle_geom_id and (g1 in self._robot_geoms or g1 == self._cube_geom_id):
                return True
        return False

    def _finger_forces(self) -> np.ndarray:
        f_left = 0.0
        f_right = 0.0
        cf = np.zeros(6, dtype=float)
        for i in range(int(self.d.ncon)):
            c = self.d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self._cube_geom_id not in (g1, g2):
                continue
            other = g2 if g1 == self._cube_geom_id else g1
            if other in self._left_finger_geoms:
                self._mj.mj_contactForce(self.m, self.d, i, cf)
                f_left += abs(float(cf[0]))
            elif other in self._right_finger_geoms:
                self._mj.mj_contactForce(self.m, self.d, i, cf)
                f_right += abs(float(cf[0]))
        return np.array([f_left, f_right], dtype=float)

    def state(self) -> SimState:
        d, a = self.d, self._cube_adr
        return SimState(
            q=d.qpos[self._q_adr].copy(),
            cube_pos=d.qpos[a:a + 3].copy(),
            cube_quat=d.qpos[a + 3:a + 7].copy(),
            dq=d.qvel[self._dq_adr].copy(),
            finger_contact_force=self._finger_forces(),
        )

    def render_rgbd(self, cam_spec: CameraSpec | None = None) -> RgbdFrame:
        spec = self._cam_spec if cam_spec is None else cam_spec
        w, h = spec.width, spec.height
        self.m.vis.global_.offwidth = max(int(self.m.vis.global_.offwidth), w)
        self.m.vis.global_.offheight = max(int(self.m.vis.global_.offheight), h)
        if self._renderer is None or self._renderer_size != (w, h):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = self._mj.Renderer(self.m, h, w)
            self._renderer_size = (w, h)
        cam_id = int(self.m.camera(self._cam_spec.name).id)
        if cam_spec is not None and cam_spec != self._cam_spec:
            self.m.cam_pos[cam_id] = list(cam_spec.eye)
            xy = mujoco_xyaxes(cam_spec)
            self.m.cam_mat0[cam_id] = np.column_stack([xy[:3], xy[3:6], np.cross(xy[:3], xy[3:6])]).reshape(9)
            self.m.cam_fovy[cam_id] = cam_spec.fovy_deg
            self._mj.mj_forward(self.m, self.d)
        r = self._renderer
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
        r.update_scene(self.d, camera=self._cam_spec.name)
        rgb = r.render().copy()

        r.enable_depth_rendering()
        r.update_scene(self.d, camera=self._cam_spec.name)
        depth = r.render().astype(np.float32, copy=True)
        r.disable_depth_rendering()

        r.enable_segmentation_rendering()
        r.update_scene(self.d, camera=self._cam_spec.name)
        seg = r.render()
        r.disable_segmentation_rendering()
        mask = (seg[:, :, 1] == int(self._mj.mjtObj.mjOBJ_GEOM)) & (seg[:, :, 0] == self._cube_geom_id)

        return RgbdFrame(
            rgb=rgb,
            depth_m=depth,
            mask=mask,
            K=intrinsics_matrix(spec),
            T_world_opt=extrinsics_world_from_opt(spec),
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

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
