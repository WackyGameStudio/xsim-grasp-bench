"""G-C0 spike: Menagerie Panda MJCF -> USD (Isaac MJCF importer), then static inspection.

Usage: python gc0_convert.py <mjcf_path> <out_dir> <report_json>
"""
import json
import os
import sys
import time
import traceback

mjcf_path, out_dir, report_path = sys.argv[1], sys.argv[2], sys.argv[3]
report = {"mjcf": mjcf_path, "out_dir": out_dir}

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import omni.kit.app  # noqa: E402

em = omni.kit.app.get_app().get_extension_manager()
em.set_extension_enabled_immediate("isaacsim.asset.importer.mjcf", True)

from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig  # noqa: E402

try:
    t0 = time.perf_counter()
    cfg = MJCFImporterConfig(mjcf_path=mjcf_path, usd_path=out_dir, import_scene=False)
    usd_path = MJCFImporter(cfg).import_mjcf()
    report["convert_s"] = round(time.perf_counter() - t0, 2)
    report["usd_path"] = usd_path
except Exception:
    report["convert_error"] = traceback.format_exc()
    usd_path = None

files = []
for root, _, names in os.walk(out_dir):
    for n in names:
        p = os.path.join(root, n)
        files.append([os.path.relpath(p, out_dir), os.path.getsize(p)])
report["files"] = sorted(files)

if usd_path:
    from pxr import Usd, UsdPhysics  # noqa: E402

    stage = Usd.Stage.Open(usd_path)
    dp = stage.GetDefaultPrim()
    report["default_prim"] = str(dp.GetPath()) if dp else None
    vsets = {}
    if dp:
        for name in dp.GetVariantSets().GetNames():
            vs = dp.GetVariantSet(name)
            vsets[name] = {"choices": vs.GetVariantNames(), "selected": vs.GetVariantSelection()}
    report["variant_sets"] = vsets
    if dp and "Physics" in vsets and "physx" in vsets["Physics"]["choices"]:
        dp.GetVariantSet("Physics").SetVariantSelection("physx")
        report["selected_physics_variant"] = "physx"

    joints, bodies, others = [], [], []
    for prim in stage.Traverse():
        tname = prim.GetTypeName()
        apis = [str(a) for a in prim.GetAppliedSchemas()]
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            rec = {
                "path": str(prim.GetPath()),
                "type": tname,
                "body0": [str(t) for t in j.GetBody0Rel().GetTargets()],
                "body1": [str(t) for t in j.GetBody1Rel().GetTargets()],
                "apis": apis,
            }
            for attr in prim.GetAttributes():
                an = attr.GetName()
                if any(k in an for k in ("drive:", "limit", "lowerLimit", "upperLimit", "axis", "mimic",
                                         "armature", "physxJoint", "mjc:")):
                    v = attr.Get()
                    try:
                        json.dumps(v)
                    except TypeError:
                        v = str(v)
                    rec[an] = v
            joints.append(rec)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rec = {"path": str(prim.GetPath())}
            if prim.HasAPI(UsdPhysics.MassAPI):
                m = UsdPhysics.MassAPI(prim)
                rec["mass"] = m.GetMassAttr().Get()
                rec["com"] = list(m.GetCenterOfMassAttr().Get() or [])
                rec["diag_inertia"] = list(m.GetDiagonalInertiaAttr().Get() or [])
                pa = m.GetPrincipalAxesAttr().Get()
                rec["principal_axes"] = [pa.GetReal(), *pa.GetImaginary()] if pa is not None else None
            else:
                rec["mass_api"] = False
            bodies.append(rec)
        if tname.startswith("Mjc") or "Tendon" in tname or any("Mimic" in a or "Tendon" in a for a in apis):
            rec = {"path": str(prim.GetPath()), "type": tname, "apis": apis}
            for attr in prim.GetAttributes():
                an = attr.GetName()
                if an.startswith(("mjc:", "newton:", "physxTendon", "physxMimic")):
                    v = attr.Get()
                    try:
                        json.dumps(v)
                    except TypeError:
                        v = str(v)
                    rec[an] = v
            for rel in prim.GetRelationships():
                rec["rel:" + rel.GetName()] = [str(t) for t in rel.GetTargets()]
            others.append(rec)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            report.setdefault("articulation_roots", []).append(str(prim.GetPath()))
    report["joints"] = joints
    report["bodies"] = bodies
    report["mjc_and_tendon_prims"] = others

# MuJoCo reference values from the same MJCF
try:
    import mujoco

    m = mujoco.MjModel.from_xml_path(mjcf_path)
    report["mujoco_version"] = mujoco.__version__
    mj = {"bodies": [], "joints": [], "actuators": [], "tendons": m.ntendon, "equalities": m.neq}
    for i in range(m.nbody):
        mj["bodies"].append({
            "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i),
            "mass": float(m.body_mass[i]),
            "ipos": m.body_ipos[i].tolist(),
            "inertia": m.body_inertia[i].tolist(),
            "iquat": m.body_iquat[i].tolist(),
        })
    for i in range(m.njnt):
        mj["joints"].append({
            "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i),
            "type": int(m.jnt_type[i]),
            "range": m.jnt_range[i].tolist(),
            "axis": m.jnt_axis[i].tolist(),
            "armature": float(m.dof_armature[m.jnt_dofadr[i]]),
            "damping": float(m.dof_damping[m.jnt_dofadr[i]]),
        })
    for i in range(m.nu):
        mj["actuators"].append({
            "name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i),
            "trntype": int(m.actuator_trntype[i]),
            "gainprm": m.actuator_gainprm[i][:3].tolist(),
            "biasprm": m.actuator_biasprm[i][:3].tolist(),
            "forcerange": m.actuator_forcerange[i].tolist(),
        })
    report["mujoco"] = mj
except Exception:
    report["mujoco_error"] = traceback.format_exc()

with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=1, default=str)
print("REPORT", report_path)
app.close()
