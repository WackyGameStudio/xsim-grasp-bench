"""Isaac Sim (PhysX) backend. Runs only inside the Isaac Sim Python after SimulationApp started
(tools/isaac_entry.py). The robot USD comes from ``isaac.convert`` (assets/usd/, not in git)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..kinematics import load_mjcf
from ..robot import ARM_JOINTS, FINGER_JOINTS, PANDA_MJCF
from ..task import TaskSpec
from .base import SimState


class IsaacBackend:
    name = "isaac"

    def __init__(self, spec: TaskSpec, usd_path: Path | None = None, fixups: bool = True, device: str = "cpu"):
        import omni.kit.app
        import omni.timeline
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

        from ..isaac.convert import PANDA_USD
        from ..isaac.scene import CUBE, ROBOT, build_stage

        usd = Path(usd_path or PANDA_USD)
        if not usd.exists():
            raise FileNotFoundError(f"{usd} missing: run `tools/isaac_entry.py convert` first")
        self.spec = spec
        self.fixups = fixups
        self.device = device
        self._sm = SimulationManager
        self._app = omni.kit.app.get_app()
        self.scene_info = build_stage(spec, usd, load_mjcf(PANDA_MJCF), fixups=fixups, device=device)
        self.art = Articulation(ROBOT)
        self.cube = RigidPrim(CUBE)
        self._timeline = omni.timeline.get_timeline_interface()
        self._timeline.play()
        self._app.update()
        names = list(self.art.dof_names)
        self._perm = np.array([names.index(n) for n in ARM_JOINTS + FINGER_JOINTS])
        self._ndof = len(names)
        self.substeps = int(round(spec.control_dt / spec.physics_dt))
        if abs(SimulationManager.get_physics_dt() - spec.physics_dt) > 1e-12:
            raise RuntimeError(f"physics dt {SimulationManager.get_physics_dt()} != {spec.physics_dt}")

    def _full(self, q9) -> np.ndarray:
        q = np.zeros((1, self._ndof), dtype=np.float32)
        q[0, self._perm] = q9
        return q

    def reset(self, cube_pose, q0) -> None:
        x, y, yaw = (float(v) for v in cube_pose)
        q = self._full(q0)
        self.art.set_dof_positions(q)
        self.art.set_dof_velocities(np.zeros_like(q))
        self.art.set_dof_position_targets(q)
        self.cube.set_world_poses(positions=[[x, y, self.spec.cube_half]],
                                  orientations=[[np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]])
        self.cube.set_velocities(linear_velocities=[[0.0, 0.0, 0.0]], angular_velocities=[[0.0, 0.0, 0.0]])
        view = self._sm.get_physics_simulation_view()
        if view is not None:
            view.update_articulations_kinematic()

    def step(self, q_target) -> None:
        self.art.set_dof_position_targets(self._full(q_target))
        self._sm.step(steps=self.substeps)

    def state(self) -> SimState:
        q = self.art.get_dof_positions().numpy().reshape(-1)[self._perm].astype(float)
        pos, ori = self.cube.get_world_poses()
        return SimState(q=q, cube_pos=pos.numpy().reshape(-1).astype(float),
                        cube_quat=ori.numpy().reshape(-1).astype(float))

    def versions(self) -> dict:
        import importlib.metadata as md

        from ..isaac.convert import importer_version

        out = {"importer_mjcf": importer_version()}
        for pkg in ("isaacsim", "isaacsim-kernel"):
            try:
                out[pkg] = md.version(pkg)
            except md.PackageNotFoundError:
                pass
        return out

    def settings(self) -> dict:
        try:
            pos_it, vel_it = self.art.get_solver_iteration_counts()
            iterations = {"position": int(pos_it.numpy().reshape(-1)[0]),
                          "velocity": int(vel_it.numpy().reshape(-1)[0])}
        except Exception as exc:  # noqa: BLE001 - attribute not authored on the imported asset
            iterations = f"unavailable ({type(exc).__name__})"
        scenes = self._sm.get_physics_scenes()
        solver = None
        try:
            from isaacsim.core.simulation_manager import PhysxScene

            solver = PhysxScene(scenes[0].path).get_solver_type() if scenes else None
        except Exception:  # noqa: BLE001 - informational only
            pass
        return {
            "physics_dt": float(self._sm.get_physics_dt()),
            "device": self.device,
            "solver": solver,
            "articulation_solver_iterations": iterations,
            "substeps": self.substeps,
            "fixups": self.fixups,
            "fixup_changes": self.scene_info["fixups"],
            "material": self.scene_info["material"],
            "imported_physics_materials": self.scene_info["imported_physics_materials"],
            "gravity": [0.0, 0.0, -9.81],
        }

    def close(self) -> None:
        self._timeline.stop()
        self._app.update()
