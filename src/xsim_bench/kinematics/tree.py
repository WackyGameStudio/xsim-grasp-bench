"""Forward kinematics and geometric Jacobians for an MJCF body tree (numpy only).

Frame rules follow MJCF: a body frame is ``parent * Trans(pos) * Rot(quat)``; each joint of the body is then
applied in order, using the body frame as updated by the previous joints:
- hinge: rotation by q about ``axis`` through ``pos``
- slide: translation by q along ``axis``
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..spatial import axis_angle_to_mat, quat_to_mat
from .mjcf import MjcfModel


@dataclass(frozen=True)
class FkResult:
    q: np.ndarray  # (nq,)
    pos: np.ndarray  # (nbody, 3) body origins, world frame
    rot: np.ndarray  # (nbody, 3, 3) body orientations, world frame
    joint_anchor: np.ndarray  # (nq, 3) world
    joint_axis: np.ndarray  # (nq, 3) world, unit


class KinematicTree:
    def __init__(self, model: MjcfModel):
        self.model = model
        self.nq = len(model.joints)
        self._body_rot = [quat_to_mat(b.quat) for b in model.bodies]
        # Joint indices of each body, and of all joints on the path from the world to each body.
        self._body_joints: list[list[int]] = []
        j = 0
        for b in model.bodies:
            self._body_joints.append(list(range(j, j + len(b.joints))))
            j += len(b.joints)
        self._ancestor_joints: list[np.ndarray] = []
        for i, b in enumerate(model.bodies):
            chain = []
            k = i
            while k >= 0:
                chain = self._body_joints[k] + chain
                k = model.bodies[k].parent
            self._ancestor_joints.append(np.array(chain, dtype=int))
        lo = [jt.range[0] if jt.range else -np.inf for jt in model.joints]
        hi = [jt.range[1] if jt.range else np.inf for jt in model.joints]
        self.lower = np.array(lo)
        self.upper = np.array(hi)

    def forward(self, q) -> FkResult:
        q = np.asarray(q, dtype=float)
        if q.shape != (self.nq,):
            raise ValueError(f"q must have shape ({self.nq},), got {q.shape}")
        nb = len(self.model.bodies)
        pos = np.empty((nb, 3))
        rot = np.empty((nb, 3, 3))
        anchor = np.empty((self.nq, 3))
        axis_w = np.empty((self.nq, 3))
        j = 0
        for i, b in enumerate(self.model.bodies):
            if b.parent < 0:
                Rp, pp = np.eye(3), np.zeros(3)
            else:
                Rp, pp = rot[b.parent], pos[b.parent]
            R = Rp @ self._body_rot[i]
            p = pp + Rp @ b.pos
            for jt in b.joints:
                a = R @ jt.axis
                anchor[j] = p + R @ jt.pos
                axis_w[j] = a
                if jt.type == "hinge":
                    Rj = axis_angle_to_mat(jt.axis, q[j])
                    p = p + R @ (jt.pos - Rj @ jt.pos)
                    R = R @ Rj
                else:
                    p = p + a * q[j]
                j += 1
            pos[i] = p
            rot[i] = R
        return FkResult(q=q, pos=pos, rot=rot, joint_anchor=anchor, joint_axis=axis_w)

    def frame(self, fk: FkResult, body: int | str, offset=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
        """World position and rotation of a frame rigidly attached to ``body`` at ``offset`` (body frame)."""
        i = self.model.body_index(body) if isinstance(body, str) else body
        return fk.pos[i] + fk.rot[i] @ np.asarray(offset, dtype=float), fk.rot[i]

    def point_jacobian(self, fk: FkResult, body: int | str, point_world) -> tuple[np.ndarray, np.ndarray]:
        """Geometric Jacobian (translational 3 x nq, rotational 3 x nq) of a point fixed to ``body``."""
        i = self.model.body_index(body) if isinstance(body, str) else body
        jp = np.zeros((3, self.nq))
        jr = np.zeros((3, self.nq))
        p = np.asarray(point_world, dtype=float)
        for j in self._ancestor_joints[i]:
            a = fk.joint_axis[j]
            if self.model.joints[j].type == "hinge":
                jp[:, j] = np.cross(a, p - fk.joint_anchor[j])
                jr[:, j] = a
            else:
                jp[:, j] = a
        return jp, jr

    def sample_q(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Uniform samples inside the joint ranges (every joint must be limited)."""
        if not np.all(np.isfinite(self.lower)) or not np.all(np.isfinite(self.upper)):
            raise ValueError("sampling needs finite limits on every joint")
        return rng.uniform(self.lower, self.upper, size=(n, self.nq))
