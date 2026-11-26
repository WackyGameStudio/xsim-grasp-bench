"""A1: does the converted asset match its source? MJCF (expected) vs USD (as imported) vs PhysX runtime, before
and after the fixups, plus two short dynamic checks against MuJoCo on the same MJCF.

Run through: <isaac python> tools/isaac_entry.py a1
"""

from __future__ import annotations

import argparse
import datetime as _dt
import math

import numpy as np

from ..kinematics import load_mjcf
from ..manifest import build_manifest, write_json
from ..paths import RESULTS_DIR
from ..robot import ARM_JOINTS, FINGER_JOINTS, HOME_Q, PANDA_MJCF
from ..task import TaskSpec
from ..isaac.fixups import expected_drives

REL_TOL = 1e-4
JOINTS = ARM_JOINTS + FINGER_JOINTS
PARK = (0.30, 0.35, 0.0)  # cube parked out of the arm's way during the dynamic checks


def _close(a, b, rel=REL_TOL, abs_=1e-9) -> bool:
    return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=rel, abs_tol=abs_)


def usd_static(stage, root: str) -> dict:
    """What the importer authored (composed stage, PhysX variant)."""
    from pxr import Usd, UsdPhysics

    joints, bodies, counts = {}, {}, {"MjcActuator": 0, "MjcTendon": 0, "PhysxTendon_api": 0, "NewtonMimicAPI": 0}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        t = prim.GetTypeName()
        if t in counts:
            counts[t] += 1
        apis = [str(a) for a in prim.GetAppliedSchemas()]
        counts["PhysxTendon_api"] += sum("Tendon" in a for a in apis)
        counts["NewtonMimicAPI"] += sum(a == "NewtonMimicAPI" for a in apis)
        if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
            angular = prim.IsA(UsdPhysics.RevoluteJoint)
            kind = "angular" if angular else "linear"
            j = UsdPhysics.RevoluteJoint(prim) if angular else UsdPhysics.PrismaticJoint(prim)
            scale = math.pi / 180 if angular else 1.0
            drive = UsdPhysics.DriveAPI(prim, kind)

            def attr(name):
                a = prim.GetAttribute(name)
                return a.Get() if a and a.HasAuthoredValue() else None

            joints[prim.GetName()] = {
                "lower": j.GetLowerLimitAttr().Get() * scale, "upper": j.GetUpperLimitAttr().Get() * scale,
                "stiffness_raw": drive.GetStiffnessAttr().Get(), "damping_raw": drive.GetDampingAttr().Get(),
                "max_force": drive.GetMaxForceAttr().Get(), "units": "per degree" if angular else "per metre",
                "physx_armature": attr("physxJoint:armature"), "newton_armature": attr("newton:armature"),
                "newton_damping": attr("newton:damping"), "mimic": "NewtonMimicAPI" in apis,
            }
        if prim.HasAPI(UsdPhysics.MassAPI) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            m = UsdPhysics.MassAPI(prim)
            bodies[prim.GetName()] = {"mass": m.GetMassAttr().Get(), "com": list(m.GetCenterOfMassAttr().Get()),
                                      "principal": sorted(m.GetDiagonalInertiaAttr().Get())}
    return {"joints": joints, "bodies": bodies, "counts": counts}


def runtime(be) -> dict:
    art = be.art
    names = list(art.dof_names)
    k, d = art.get_dof_gains()
    lo, hi = art.get_dof_limits()
    vals = {"stiffness": k, "damping": d, "armature": art.get_dof_armatures(), "max_effort": art.get_dof_max_efforts(),
            "lower": lo, "upper": hi}
    vals = {key: v.numpy().reshape(-1) for key, v in vals.items()}
    joints = {n: {key: float(v[i]) for key, v in vals.items()} for i, n in enumerate(names)}
    links = list(art.link_names)
    masses = art.get_link_masses().numpy().reshape(-1)
    inert = art.get_link_inertias().numpy().reshape(len(links), 3, 3)
    coms, _ = art.get_link_coms()
    coms = coms.numpy().reshape(-1, 3)
    bodies = {n: {"mass": float(masses[i]), "principal": sorted(np.linalg.eigvalsh(0.5 * (inert[i] + inert[i].T)).tolist()),
                  "com": coms[i].tolist()} for i, n in enumerate(links)}
    return {"joints": joints, "bodies": bodies}


def dynamic_checks(backend) -> dict:
    """Hold home for 1 s, then step joint4 by +0.3 rad and hold 1 s. Arm joint errors (rad) at the end of each."""
    q0 = HOME_Q.copy()
    backend.reset(PARK, q0)
    for _ in range(50):
        backend.step(q0)
    hold = backend.state().q[:7] - q0[:7]
    tgt = q0.copy()
    tgt[3] += 0.3
    for _ in range(50):
        backend.step(tgt)
    step = backend.state().q[:7] - tgt[:7]
    return {"hold_home_err_rad": hold.tolist(), "hold_home_max_abs_mrad": float(np.max(np.abs(hold)) * 1e3),
            "step_j4_err_rad": step.tolist(), "step_j4_max_abs_mrad": float(np.max(np.abs(step)) * 1e3)}


def mimic_check(be) -> dict:
    """Drive only finger_joint2 (finger_joint1 has no drive) from open to closed for 0.5 s. If the MJCF equality
    survived the conversion as a coupling, finger_joint1 follows."""
    art = be.art
    q0 = HOME_Q.copy()
    # Reset first: the backend rebuilds the PhysX scene from the stage on reset, which would undo runtime gains.
    be.reset(PARK, q0)
    k, d = art.get_dof_gains()
    k, d = k.numpy().copy(), d.numpy().copy()
    names = list(art.dof_names)
    i1, i2 = names.index("finger_joint1"), names.index("finger_joint2")
    k[0, i1], d[0, i1] = 0.0, 0.0
    k[0, i2], d[0, i2] = 50.0, 6.0
    art.set_dof_gains(stiffnesses=k, dampings=d)
    tgt = q0.copy()
    tgt[7], tgt[8] = 0.04, 0.0
    for _ in range(25):
        be.step(tgt)
    q = be.state().q
    # Coupled: finger_joint1 (no drive) moved with finger_joint2 instead of staying open.
    coupled = abs(q[7] - q[8]) < 1e-3 and q[8] < 0.03
    return {"finger_joint1": float(q[7]), "finger_joint2": float(q[8]), "coupled": bool(coupled)}


def build_rows(model, exp_drives, usd, rt_before, rt_after) -> list[dict]:
    rows = []

    def row(group, item, expected, usd_v, before, after, verdict, note=""):
        rows.append({"group": group, "item": item, "expected": expected, "usd": usd_v, "runtime_before": before,
                     "runtime_after": after, "verdict": verdict, "note": note})

    def verdict(ok_before, ok_after):
        if ok_before and ok_after:
            return "match"
        if ok_after:
            return "fixed"
        return "mismatch"

    for b in model.bodies:
        exp_m, exp_I, exp_c = b.inertial.mass, b.inertial.principal_moments().tolist(), b.inertial.pos.tolist()
        u, rb, ra = usd["bodies"].get(b.name), rt_before["bodies"].get(b.name), rt_after["bodies"].get(b.name)
        okb = _close(exp_m, rb and rb["mass"])
        oka = _close(exp_m, ra and ra["mass"])
        row("mass (kg)", b.name, exp_m, u and u["mass"], rb and rb["mass"], ra and ra["mass"], verdict(okb, oka))
        eb = rb and max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(rb["principal"], exp_I))
        ea = ra and max(abs(x - y) / max(abs(y), 1e-12) for x, y in zip(ra["principal"], exp_I))
        row("principal inertia (rel. err)", b.name, 0.0, None, eb, ea,
            verdict(eb is not None and eb < 1e-3, ea is not None and ea < 1e-3), "float32 at runtime")
        cb = rb and float(np.linalg.norm(np.subtract(rb["com"], exp_c)))
        ca = ra and float(np.linalg.norm(np.subtract(ra["com"], exp_c)))
        row("COM offset (m)", b.name, 0.0, None, cb, ca, verdict(cb is not None and cb < 1e-6, ca is not None and ca < 1e-6))

    for j in model.joints:
        rb, ra, u = rt_before["joints"][j.name], rt_after["joints"][j.name], usd["joints"][j.name]
        okb = _close(j.range[0], rb["lower"], abs_=1e-6) and _close(j.range[1], rb["upper"], abs_=1e-6)
        oka = _close(j.range[0], ra["lower"], abs_=1e-6) and _close(j.range[1], ra["upper"], abs_=1e-6)
        row("joint limits (rad / m)", j.name, list(j.range), [u["lower"], u["upper"]], [rb["lower"], rb["upper"]],
            [ra["lower"], ra["upper"]], verdict(okb, oka))
        d = exp_drives.get(j.name)
        if d is not None:
            unit = "N*m/rad" if d.kind == "angular" else "N/m"
            row(f"drive stiffness ({unit})", j.name, d.stiffness, u["stiffness_raw"], rb["stiffness"], ra["stiffness"],
                verdict(_close(d.stiffness, rb["stiffness"]), _close(d.stiffness, ra["stiffness"])),
                f"USD value is {u['units']}" + (f"; tendon servo split ({d.source})" if "tendon" in d.source else ""))
            row(f"drive damping ({unit.replace('/', '*s/')})", j.name, d.damping, u["damping_raw"], rb["damping"],
                ra["damping"], verdict(_close(d.damping, rb["damping"]), _close(d.damping, ra["damping"])))
            if d.max_force is not None:
                row("drive force limit", j.name, d.max_force, u["max_force"], rb["max_effort"], ra["max_effort"],
                    verdict(_close(d.max_force, rb["max_effort"]), _close(d.max_force, ra["max_effort"])))
        row("armature", j.name, j.armature, {"physx": u["physx_armature"], "newton": u["newton_armature"]},
            rb["armature"], ra["armature"],
            verdict(_close(j.armature, rb["armature"]), _close(j.armature, ra["armature"])))
        if d is not None:
            # PhysX has no passive joint damping field; the fixups fold it into the drive damping.
            row("passive joint damping (folded into drive)", j.name, j.damping, {"newton": u["newton_damping"]},
                rb["damping"] - d.servo_damping, ra["damping"] - d.servo_damping,
                verdict(_close(j.damping, rb["damping"] - d.servo_damping, abs_=1e-3),
                        _close(j.damping, ra["damping"] - d.servo_damping, abs_=1e-3)),
                "runtime value = drive damping - servo kd")
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="A1 asset conversion check")
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    args = ap.parse_args(argv)

    import omni.usd

    from ..backends.isaac_backend import IsaacBackend
    from ..backends.mujoco_backend import MujocoBackend
    from ..isaac.scene import ROBOT

    spec = TaskSpec()
    model = load_mjcf(PANDA_MJCF)
    exp = expected_drives(model)

    be = IsaacBackend(spec, fixups=False)
    usd = usd_static(omni.usd.get_context().get_stage(), ROBOT)
    rt_before = runtime(be)
    dyn_before = dynamic_checks(be)
    mimic_before = mimic_check(be)
    versions = be.versions()
    be.close()

    be = IsaacBackend(spec, fixups=True)
    rt_after = runtime(be)
    dyn_after = dynamic_checks(be)
    settings = be.settings()
    mimic_after = mimic_check(be)
    be.close()

    mj = MujocoBackend(spec)
    dyn_mujoco = dynamic_checks(mj)

    rows = build_rows(model, exp, usd, rt_before, rt_after)
    rows.append({"group": "finger coupling", "item": "equality finger_joint1 = finger_joint2",
                 "expected": "coupled", "usd": f"NewtonMimicAPI on {usd['counts']['NewtonMimicAPI']} joint(s)",
                 "runtime_before": mimic_before, "runtime_after": mimic_after,
                 "verdict": ("match" if mimic_before["coupled"] and mimic_after["coupled"]
                             else "fixed" if mimic_after["coupled"] else "mismatch"),
                 "note": "only finger_joint2 driven for 0.5 s; finger_joint1 must follow"})
    for name, key in (("hold home 1 s, max arm error (mrad)", "hold_home_max_abs_mrad"),
                      ("joint4 +0.3 rad step, max arm error after 1 s (mrad)", "step_j4_max_abs_mrad")):
        m, b, a = dyn_mujoco[key], dyn_before[key], dyn_after[key]
        rows.append({"group": "dynamics vs MuJoCo", "item": name, "expected": m, "usd": None, "runtime_before": b,
                     "runtime_after": a, "verdict": verdict_dyn(m, b, a),
                     "note": f"relative difference before {abs(b - m) / m:+.1%}, after {abs(a - m) / m:+.1%}"})

    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    summary = {"schema": "xsim-a1/v1", "verdicts": counts, "rows": rows, "usd_counts": usd["counts"],
               "dynamics": {"mujoco": dyn_mujoco, "isaac_before": dyn_before, "isaac_after": dyn_after}}
    out = RESULTS_DIR / "a1" / args.tag
    write_json(out / "summary.json", summary)
    manifest = build_manifest("a1", {"task": spec.to_dict()}, {"panda_mjcf": PANDA_MJCF},
                              {**versions, **mj.versions()})
    manifest["simulator_settings"] = settings
    write_json(out / "manifest.json", manifest)
    (out / "a1_table.md").write_text(markdown_table(rows), encoding="utf-8", newline="\n")
    print(f"A1 -> {out}: {counts}")
    for r in rows:
        if r["verdict"] != "match":
            print(f"  [{r['verdict']}] {r['group']} / {r['item']}: expected {r['expected']}, "
                  f"before {r['runtime_before']}, after {r['runtime_after']}")


def verdict_dyn(m: float, b: float, a: float, tol: float = 0.10) -> str:
    ok_b = abs(b - m) <= tol * abs(m)
    ok_a = abs(a - m) <= tol * abs(m)
    return "match" if ok_b and ok_a else ("fixed" if ok_a else "mismatch")


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    if isinstance(v, dict):
        return ", ".join(f"{k} {_fmt(x)}" for k, x in v.items())
    return str(v)


def markdown_table(rows: list[dict]) -> str:
    """Compact table: every non-matching row, and one line per group for the matching ones."""
    lines = ["| group | item | expected (MJCF) | USD as imported | PhysX before fix | PhysX after fix | verdict |",
             "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |"]
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    for g, rs in groups.items():
        if all(r["verdict"] == "match" for r in rs) and len(rs) > 1:
            lines.append(f"| {g} | all {len(rs)} | | | | | match |")
            continue
        for r in rs:
            lines.append(f"| {g} | {r['item']} | {_fmt(r['expected'])} | {_fmt(r['usd'])} | {_fmt(r['runtime_before'])} "
                         f"| {_fmt(r['runtime_after'])} | {r['verdict']} |")
    return "\n".join(lines) + "\n"

