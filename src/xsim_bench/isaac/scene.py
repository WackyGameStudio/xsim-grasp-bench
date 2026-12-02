"""Isaac Sim stage for the pick task: converted Panda (PhysX variant), static floor, free cube, one material."""

from __future__ import annotations

from pathlib import Path

from ..kinematics.mjcf import MjcfModel
from ..task import PickPlaceSpec, TaskSpec
from .fixups import apply_fixups

ROBOT = "/World/panda"
CUBE = "/World/cube"
OBSTACLE = "/World/obstacle"
FLOOR = "/World/floor"
MATERIAL = "/World/PhysicsMaterials/contact"
GRAVITY = (0.0, 0.0, -9.81)
ARTICULATION_ITERATIONS = (32, 1)  # PhysX articulation solver (position, velocity); PhysxArticulationAPI defaults


def _material(stage, path: str, friction: float):
    from pxr import UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr().Set(friction)
    api.CreateDynamicFrictionAttr().Set(friction)
    api.CreateRestitutionAttr().Set(0.0)
    return mat


def _bind(prim, mat) -> None:
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")


def existing_physics_materials(stage, root: str) -> list[dict]:
    """Physics materials bound under ``root`` before our binding (what the importer authored)."""
    from pxr import Usd, UsdPhysics, UsdShade

    out = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if not prim.HasAPI(UsdShade.MaterialBindingAPI):
            continue
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            api = UsdPhysics.MaterialAPI(mat.GetPrim())
            out.append({"prim": str(prim.GetPath()), "material": str(mat.GetPath()),
                        "static": api.GetStaticFrictionAttr().Get(), "dynamic": api.GetDynamicFrictionAttr().Get()})
    return out


def build_stage(spec: TaskSpec | PickPlaceSpec, robot_usd: Path, model: MjcfModel, fixups: bool = True, device: str = "cpu") -> dict:
    """Create a fresh stage. Returns what was authored (fixup changes, pre-existing materials)."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = stage_utils.create_new_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    SimulationManager.setup_simulation(dt=spec.physics_dt, device=device)
    for scene in SimulationManager.get_physics_scenes():
        scene.set_gravity(GRAVITY)

    stage_utils.add_reference_to_stage(usd_path=str(robot_usd), path=ROBOT, variants=[("Physics", "physx")])
    imported_materials = existing_physics_materials(stage, ROBOT)
    changes = apply_fixups(stage, ROBOT, model) if fixups else []
    # The importer no longer authors PhysxArticulationAPI, so the solver iteration counts were implicit. Author the
    # PhysX schema defaults explicitly so the run records what it used.
    from pxr import PhysxSchema, Usd

    root = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)) if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    art_api = PhysxSchema.PhysxArticulationAPI.Apply(root)
    art_api.CreateSolverPositionIterationCountAttr(ARTICULATION_ITERATIONS[0])
    art_api.CreateSolverVelocityIterationCountAttr(ARTICULATION_ITERATIONS[1])

    mat = _material(stage, MATERIAL, spec.friction)
    _bind(stage.GetPrimAtPath(ROBOT), mat)

    floor = UsdGeom.Cube.Define(stage, FLOOR)
    floor.CreateSizeAttr(1.0)
    xf = UsdGeom.XformCommonAPI(floor)
    xf.SetTranslate(Gf.Vec3d(0.0, 0.0, -0.05))
    xf.SetScale(Gf.Vec3f(4.0, 4.0, 0.1))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    _bind(floor.GetPrim(), mat)

    shape = getattr(spec, "object_shape", "cube")
    if shape == "cylinder":
        r, _, cyl_h = spec.object_dims
        cube = UsdGeom.Cylinder.Define(stage, CUBE)
        cube.CreateRadiusAttr(float(r))
        cube.CreateHeightAttr(float(cyl_h))
        cube.CreateAxisAttr("Z")
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.65, 0.85)])
        UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d(0.5, 0.0, spec.cube_half))
    elif shape == "box":
        sx, sy, sz = spec.object_dims
        cube = UsdGeom.Cube.Define(stage, CUBE)
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.78, 0.45)])
        xf_obj = UsdGeom.XformCommonAPI(cube)
        xf_obj.SetTranslate(Gf.Vec3d(0.5, 0.0, spec.cube_half))
        xf_obj.SetScale(Gf.Vec3f(float(sx), float(sy), float(sz)))
    else:
        cube = UsdGeom.Cube.Define(stage, CUBE)
        cube.CreateSizeAttr(spec.cube_size)
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.3, 0.2)])
        UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d(0.5, 0.0, spec.cube_half))
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(spec.cube_mass)
    _bind(cube.GetPrim(), mat)

    bound_to = [ROBOT, FLOOR, CUBE]
    obs = getattr(spec, "obstacle", None)
    if obs is not None:
        obstacle = UsdGeom.Cube.Define(stage, OBSTACLE)
        obstacle.CreateSizeAttr(1.0)
        obstacle.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.55, 0.60)])
        xf_obs = UsdGeom.XformCommonAPI(obstacle)
        xf_obs.SetTranslate(Gf.Vec3d(*[float(v) for v in obs.center]))
        xf_obs.SetScale(Gf.Vec3f(*[float(2.0 * v) for v in obs.half_extents]))
        UsdPhysics.CollisionAPI.Apply(obstacle.GetPrim())
        _bind(obstacle.GetPrim(), mat)
        bound_to.append(OBSTACLE)

    return {"fixups": changes, "imported_physics_materials": imported_materials,
            "articulation_root": str(root.GetPath()),
            "articulation_solver_iterations": {"position": ARTICULATION_ITERATIONS[0],
                                               "velocity": ARTICULATION_ITERATIONS[1], "authored": True},
            "material": {"static": spec.friction, "dynamic": spec.friction, "restitution": 0.0,
                         "bound_to": bound_to}}
