"""K1: forward-kinematics cross-check.

Reference: our NumPy FK built directly from the MJCF (``xsim_bench.kinematics``).
Columns: simulators evaluated at the same joint samples. This module provides the MuJoCo column; the
Isaac Sim column is added separately because it runs in the Isaac Python environment.

Run: uv run python -m xsim_bench.experiments.k1 --n 1000 --seed 0
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import time

import numpy as np

from ..kinematics import KinematicTree, load_mjcf
from ..manifest import build_manifest, write_json
from ..paths import RESULTS_DIR
from ..robot import HOME_Q, PANDA_MJCF, TCP_BODY, TCP_OFFSET
from ..spatial import rotation_angle


def numpy_fk_batch(tree: KinematicTree, qs: np.ndarray) -> dict[str, np.ndarray]:
    n, nb = len(qs), len(tree.model.bodies)
    pos = np.empty((n, nb, 3))
    rot = np.empty((n, nb, 3, 3))
    tcp = np.empty((n, 3))
    jac = np.empty((n, 6, tree.nq))
    tcp_body = tree.model.body_index(TCP_BODY)
    for k, q in enumerate(qs):
        fk = tree.forward(q)
        pos[k], rot[k] = fk.pos, fk.rot
        tcp[k], _ = tree.frame(fk, tcp_body, TCP_OFFSET)
        jp, jr = tree.point_jacobian(fk, tcp_body, tcp[k])
        jac[k] = np.vstack([jp, jr])
    return {"pos": pos, "rot": rot, "tcp": tcp, "jac": jac}


def mujoco_fk_batch(qs: np.ndarray, body_names: tuple[str, ...], joint_names: tuple[str, ...]) -> dict:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(PANDA_MJCF))
    d = mujoco.MjData(m)
    mj_joints = tuple(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt))
    if mj_joints != joint_names:
        raise RuntimeError(f"joint order differs: {mj_joints} vs {joint_names}")
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in body_names]
    tcp_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, TCP_BODY)
    n = len(qs)
    pos = np.empty((n, len(ids), 3))
    rot = np.empty((n, len(ids), 3, 3))
    tcp = np.empty((n, 3))
    jac = np.empty((n, 6, m.nv))
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    for k, q in enumerate(qs):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)  # mj_jac needs cdof / subtree_com
        pos[k] = d.xpos[ids]
        rot[k] = d.xmat[ids].reshape(-1, 3, 3)
        tcp[k] = d.xpos[tcp_id] + d.xmat[tcp_id].reshape(3, 3) @ TCP_OFFSET
        mujoco.mj_jac(m, d, jacp, jacr, tcp[k], tcp_id)
        jac[k] = np.vstack([jacp, jacr])
    return {"pos": pos, "rot": rot, "tcp": tcp, "jac": jac, "version": mujoco.__version__}


def _stats(x: np.ndarray) -> dict:
    return {"max": float(np.max(x)), "p99": float(np.percentile(x, 99)), "mean": float(np.mean(x))}


def compare(ref: dict, other: dict, body_names: tuple[str, ...]) -> dict:
    n = len(ref["pos"])
    pos_err = np.linalg.norm(ref["pos"] - other["pos"], axis=-1)  # (n, nb)
    rot_err = np.array([[rotation_angle(ref["rot"][k, b], other["rot"][k, b]) for b in range(len(body_names))]
                        for k in range(n)])
    out = {
        "bodies": {name: {"pos_m": _stats(pos_err[:, i]), "rot_rad": _stats(rot_err[:, i])}
                   for i, name in enumerate(body_names)},
        "all_bodies": {"pos_m": _stats(pos_err), "rot_rad": _stats(rot_err)},
        "tcp_pos_m": _stats(np.linalg.norm(ref["tcp"] - other["tcp"], axis=-1)),
    }
    if "jac" in other:
        out["tcp_jacobian_abs"] = _stats(np.abs(ref["jac"] - other["jac"]).reshape(n, -1).max(axis=1))
    return out


def isaac_fk_batch(qs: np.ndarray, body_names: tuple[str, ...]) -> dict:
    """Link poses from PhysX after teleporting the joints (no stepping). Needs the Isaac Sim Python."""
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager

    from ..backends.isaac_backend import IsaacBackend
    from ..spatial import quat_to_mat_batch
    from ..task import TaskSpec

    be = IsaacBackend(TaskSpec())
    link_paths = list(be.art.link_paths[0])
    link_names = [p.rsplit("/", 1)[-1] for p in link_paths]
    idx = [link_names.index(b) for b in body_names]
    links = RigidPrim([link_paths[i] for i in idx])
    # Wrapping new prims while the simulation runs invalidates the existing tensor views; the backend reset rebuilds
    # the PhysX scene so every view (articulation and links) is created against the same simulation.
    be.reset((0.30, 0.35, 0.0), HOME_Q)
    view = SimulationManager.get_physics_simulation_view()
    tcp_i = body_names.index(TCP_BODY)
    n = len(qs)
    pos = np.empty((n, len(idx), 3))
    rot = np.empty((n, len(idx), 3, 3))
    for k, q in enumerate(qs):
        be.art.set_dof_positions(be._full(q))
        view.update_articulations_kinematic()
        p, o = links.get_world_poses()
        pos[k] = p.numpy().reshape(-1, 3)
        rot[k] = quat_to_mat_batch(o.numpy().reshape(-1, 4))
    tcp = pos[:, tcp_i] + np.einsum("nij,j->ni", rot[:, tcp_i], TCP_OFFSET)
    versions = be.versions()
    be.close()
    return {"pos": pos, "rot": rot, "tcp": tcp, "versions": versions}


def main_isaac(argv: list[str] | None = None) -> None:
    """K1 Isaac column (run through tools/isaac_entry.py k1)."""
    ap = argparse.ArgumentParser(description="K1 Isaac Sim column")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    args = ap.parse_args(argv)
    model = load_mjcf(PANDA_MJCF)
    tree = KinematicTree(model)
    qs = tree.sample_q(args.n, np.random.default_rng(args.seed))
    ref = numpy_fk_batch(tree, qs)
    t0 = time.perf_counter()
    isaac = isaac_fk_batch(qs, model.body_names)
    t_is = time.perf_counter() - t0
    # The fixed base (link0) is not exactly at the origin in PhysX: the world joint is solved as a constraint and
    # yields slightly under the arm's weight. Expressing every link in Isaac's own link0 frame separates that from
    # the forward kinematics (in the reference, link0 is the world frame).
    base = model.body_names.index("link0")
    R0 = isaac["rot"][:, base]
    p0 = isaac["pos"][:, base]
    base_frame = {
        "pos": np.einsum("nji,nbj->nbi", R0, isaac["pos"] - p0[:, None, :]),
        "rot": np.einsum("nji,nbjk->nbik", R0, isaac["rot"]),
        "tcp": np.einsum("nji,nj->ni", R0, isaac["tcp"] - p0),
    }
    summary = {
        "schema": "xsim-k1/v1",
        "n": args.n,
        "seed": args.seed,
        "reference": "numpy_fk(mjcf)",
        "tcp": {"body": TCP_BODY, "offset_m": TCP_OFFSET.tolist()},
        "q_sha256": hashlib.sha256(qs.tobytes()).hexdigest(),
        "columns": {"isaac": compare(ref, isaac, model.body_names),
                    "isaac_in_base_frame": compare(ref, base_frame, model.body_names)},
        "base_offset": {"pos_m_mean": float(np.mean(np.linalg.norm(p0, axis=1))),
                        "rot_rad_mean": float(np.mean([rotation_angle(np.eye(3), R) for R in R0]))},
        "note": "PhysX link poses are float32; USD converted by the Isaac MJCF importer",
    }
    out = RESULTS_DIR / "k1" / args.tag / "isaac"
    write_json(out / "summary.json", summary)
    write_json(out / "manifest.json", {
        **build_manifest("k1", {"n": args.n, "seed": args.seed, "column": "isaac"}, {"panda_mjcf": PANDA_MJCF},
                         isaac["versions"]),
        "timing": {"isaac_teleport_and_read_us_per_sample": 1e6 * t_is / args.n},
    })
    col = summary["columns"]["isaac"]
    print(f"K1 isaac n={args.n} seed={args.seed} -> {out}")
    print(f"{'body':14}{'pos max (m)':>14}{'rot max (rad)':>15}")
    for name, s in col["bodies"].items():
        print(f"{name:14}{s['pos_m']['max']:14.3e}{s['rot_rad']['max']:15.3e}")
    print(f"TCP pos max {col['tcp_pos_m']['max']:.3e} m")
    bf = summary["columns"]["isaac_in_base_frame"]
    print(f"base offset {summary['base_offset']}; in the link0 frame: all links pos max "
          f"{bf['all_bodies']['pos_m']['max']:.3e} m, rot max {bf['all_bodies']['rot_rad']['max']:.3e} rad, "
          f"TCP max {bf['tcp_pos_m']['max']:.3e} m")


def run(n: int, seed: int) -> tuple[dict, dict]:
    model = load_mjcf(PANDA_MJCF)
    tree = KinematicTree(model)
    qs = tree.sample_q(n, np.random.default_rng(seed))

    t0 = time.perf_counter()
    ref = numpy_fk_batch(tree, qs)
    t_np = time.perf_counter() - t0
    t0 = time.perf_counter()
    mj = mujoco_fk_batch(qs, model.body_names, model.joint_names)
    t_mj = time.perf_counter() - t0

    summary = {
        "schema": "xsim-k1/v1",
        "n": n,
        "seed": seed,
        "reference": "numpy_fk(mjcf)",
        "tcp": {"body": TCP_BODY, "offset_m": TCP_OFFSET.tolist()},
        "q_sha256": hashlib.sha256(qs.tobytes()).hexdigest(),
        "columns": {"mujoco": compare(ref, mj, model.body_names)},
    }
    timing = {
        "numpy_fk_plus_jac_us_per_sample": 1e6 * t_np / n,
        "mujoco_kinematics_plus_jac_us_per_sample": 1e6 * t_mj / n,
    }
    return summary, {"timing": timing, "mujoco_version": mj["version"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    args = ap.parse_args(argv)

    summary, extra = run(args.n, args.seed)
    out = RESULTS_DIR / "k1" / args.tag
    write_json(out / "summary.json", summary)
    write_json(
        out / "manifest.json",
        {
            **build_manifest("k1", {"n": args.n, "seed": args.seed}, {"panda_mjcf": PANDA_MJCF},
                             {"mujoco": extra["mujoco_version"]}),
            "timing": extra["timing"],
        },
    )
    col = summary["columns"]["mujoco"]
    print(f"K1 n={args.n} seed={args.seed} -> {out}")
    print(f"{'body':14}{'pos max (m)':>14}{'rot max (rad)':>15}")
    for name, s in col["bodies"].items():
        print(f"{name:14}{s['pos_m']['max']:14.3e}{s['rot_rad']['max']:15.3e}")
    print(f"TCP pos max {col['tcp_pos_m']['max']:.3e} m, TCP Jacobian max |diff| {col['tcp_jacobian_abs']['max']:.3e}")
    for k, v in extra["timing"].items():
        print(f"{k}: {v:.1f}")


if __name__ == "__main__":
    main()
