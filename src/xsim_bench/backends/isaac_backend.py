"""Isaac Sim (PhysX) backend. Runs only inside the Isaac Sim Python after SimulationApp started
(tools/isaac_entry.py). The robot USD comes from ``isaac.convert`` (assets/usd/, not in git)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..kinematics import KinematicTree, load_mjcf
from ..perception.camera import DEFAULT_CAMERA, CameraSpec, extrinsics_world_from_opt, intrinsics_matrix
from ..planning.collision import min_obstacle_clearance
from ..robot import ARM_JOINTS, FINGER_JOINTS, PANDA_MJCF
from ..task import PickPlaceSpec, TaskSpec
from .base import RgbdFrame, SimState


class IsaacBackend:
    name = "isaac"

    def __init__(self, spec: TaskSpec | PickPlaceSpec, usd_path: Path | None = None, fixups: bool = True, device: str = "cpu",
                 fresh_scene_per_episode: bool = True):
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
        self.fresh_scene_per_episode = fresh_scene_per_episode
        self.device = device
        self._sm = SimulationManager
        self._app = omni.kit.app.get_app()
        self._mjcf_model = load_mjcf(PANDA_MJCF)
        self._tree = KinematicTree(self._mjcf_model)
        self.scene_info = build_stage(spec, usd, self._mjcf_model, fixups=fixups, device=device)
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
        self._rep_ctx = None

    def _full(self, q9) -> np.ndarray:
        q = np.zeros((1, self._ndof), dtype=np.float32)
        q[0, self._perm] = q9
        return q

    def reset(self, cube_pose, q0) -> None:
        x, y, yaw = (float(v) for v in cube_pose)
        if self.fresh_scene_per_episode:
            # Overwriting joint and body states keeps PhysX internals (contact cache, solver warm start) from the
            # previous episode, which made the same pose give slightly different trajectories depending on what ran
            # before it. Stop/play rebuilds the PhysX scene from the stage, so every episode starts the same way.
            self._timeline.stop()
            self._app.update()
            self._timeline.play()
            self._app.update()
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
        try:
            dq = self.art.get_dof_velocities().numpy().reshape(-1)[self._perm].astype(float)
        except Exception:  # noqa: BLE001
            dq = None
        pos, ori = self.cube.get_world_poses()
        return SimState(
            q=q,
            cube_pos=pos.numpy().reshape(-1).astype(float),
            cube_quat=ori.numpy().reshape(-1).astype(float),
            dq=dq,
            finger_contact_force=None,
        )

    def _ensure_rep_camera(self, spec: CameraSpec):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom, UsdLux

        if self._rep_ctx is not None and self._rep_ctx["spec"] == spec:
            return self._rep_ctx

        stage = omni.usd.get_context().get_stage()
        if not stage.GetPrimAtPath("/World/Render/Dome").IsValid():
            dome = UsdLux.DomeLight.Define(stage, "/World/Render/Dome")
            dome.CreateIntensityAttr(700.0)
            dome.CreateColorAttr(Gf.Vec3f(0.85, 0.9, 1.0))
            sun = UsdLux.DistantLight.Define(stage, "/World/Render/Sun")
            sun.CreateIntensityAttr(2500.0)
            sun.CreateAngleAttr(1.0)
            UsdGeom.XformCommonAPI(sun).SetRotate(Gf.Vec3f(-50.0, 25.0, 0.0))

        camera = rep.create.camera(
            position=tuple(spec.eye),
            look_at=tuple(spec.lookat),
            focal_length=spec.usd_focal_length_mm(),
            horizontal_aperture=spec.horizontal_aperture_mm,
            clipping_range=(0.05, 10.0),
        )
        # Ensure clippingRange is authored even if rep.create.camera wraps the camera under an Xform.
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Camera) and str(prim.GetPath()).startswith("/Replicator"):
                UsdGeom.Camera(prim).GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 10.0))
        product = rep.create.render_product(camera, (spec.width, spec.height))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        seg = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
        for ann in (rgb, depth, seg):
            ann.attach([product])
        self._rep_ctx = {"spec": spec, "rep": rep, "rgb": rgb, "depth": depth, "seg": seg}
        return self._rep_ctx

    def render_rgbd(self, cam_spec: CameraSpec | None = None) -> RgbdFrame:
        spec = DEFAULT_CAMERA if cam_spec is None else cam_spec
        ctx = self._ensure_rep_camera(spec)
        ctx["rep"].orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=False)
        rgb = np.asarray(ctx["rgb"].get_data())[..., :3].astype(np.uint8, copy=True)
        depth = np.asarray(ctx["depth"].get_data(), dtype=np.float32).copy()
        seg_raw = ctx["seg"].get_data()
        seg_data = np.asarray(seg_raw["data"])
        id_to_labels = seg_raw.get("info", {}).get("idToLabels", {})
        target_ids = [
            int(k)
            for k, v in id_to_labels.items()
            if isinstance(v, str) and (v == "/World/cube" or v.startswith("/World/cube/"))
        ]
        mask = np.isin(seg_data, target_ids) if target_ids else np.zeros(depth.shape, dtype=bool)
        return RgbdFrame(
            rgb=rgb,
            depth_m=depth,
            mask=mask,
            K=intrinsics_matrix(spec),
            T_world_opt=extrinsics_world_from_opt(spec),
        )

    def obstacle_hit(self) -> bool:
        obs = getattr(self.spec, "obstacle", None)
        if obs is None:
            return False
        s = self.state()
        c = np.asarray(obs.center, dtype=float)
        he = np.asarray(obs.half_extents, dtype=float)
        if np.all(np.abs(s.cube_pos - c) <= he + 0.02):
            return True
        return min_obstacle_clearance(self._tree, s.q, obs, carried_radius=0.0) < -0.002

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

    def diverged(self) -> bool:
        return False  # non-finite states are caught by the episode runner

    def settings(self) -> dict:
        def readback(fn):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - informational only
                return f"unavailable ({type(exc).__name__})"

        def iters():
            p, v = self.art.get_solver_iteration_counts()
            return {"position": int(p.numpy().reshape(-1)[0]), "velocity": int(v.numpy().reshape(-1)[0])}

        iterations = {"authored": self.scene_info["articulation_solver_iterations"], "readback": readback(iters)}
        self_collisions = readback(lambda: bool(self.art.get_enabled_self_collisions().numpy().reshape(-1)[0]))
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
            "articulation_self_collisions": self_collisions,
            "substeps": self.substeps,
            "fixups": self.fixups,
            "fresh_scene_per_episode": self.fresh_scene_per_episode,
            "fixup_changes": self.scene_info["fixups"],
            "material": self.scene_info["material"],
            "imported_physics_materials": self.scene_info["imported_physics_materials"],
            "gravity": [0.0, 0.0, -9.81],
        }

    def close(self) -> None:
        self._timeline.stop()
        self._app.update()
