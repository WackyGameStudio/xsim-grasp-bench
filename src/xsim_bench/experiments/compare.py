"""Paired comparison of two X1 runs on the same poses (default: MuJoCo vs Isaac Sim with fixups).

Run: uv run python -m xsim_bench.experiments.compare --tag 20261126
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ..manifest import write_json
from ..paths import RESULTS_DIR
from ..stats import describe, mcnemar_exact, wilson

PAIRED_METRICS = ("push_mm", "slip_mm", "rot_in_hand_deg", "lift_mm", "centre_err_mm", "cube_z0_mm",
                  "finger_gap_end_mm")


def load(path: Path) -> list[dict]:
    with open(path / "episodes.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_conditions(path: Path) -> dict:
    """What must match for two runs to be paired: task, seed, n. Backend options are reported, not required."""
    s = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    m = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    return {"task_digest": s["task_digest"], "seed": s["seed"], "n": s["n"],
            "backend": s["backend"], "backend_kwargs": m["params"].get("backend_kwargs", {}),
            "git": m["git"], "versions": m["versions"]}


def check_paired(ca: dict, cb: dict) -> None:
    for key in ("task_digest", "seed", "n"):
        if ca[key] != cb[key]:
            raise SystemExit(f"runs are not comparable: {key} differs ({ca[key]} vs {cb[key]})")


def compare(a: list[dict], b: list[dict], name_a: str, name_b: str) -> dict:
    if len(a) != len(b):
        raise ValueError("runs have different episode counts")
    for ea, eb in zip(a, b):
        if ea["index"] != eb["index"] or not np.allclose(ea["pose"], eb["pose"]):
            raise ValueError(f"episode {ea['index']}: poses differ, runs are not paired")
    sa = np.array([e["success"] for e in a])
    sb = np.array([e["success"] for e in b])
    ha = np.array([bool(e.get("held")) for e in a])
    hb = np.array([bool(e.get("held")) for e in b])
    both, only_a, only_b, neither = (int(np.sum(sa & sb)), int(np.sum(sa & ~sb)), int(np.sum(~sa & sb)),
                                     int(np.sum(~sa & ~sb)))
    fa = [e["failure"] or "success" for e in a]
    fb = [e["failure"] or "success" for e in b]
    cross = Counter(zip(fa, fb))
    paired = {}
    for m in PAIRED_METRICS:
        xa = np.array([e.get(m, np.nan) for e in a], dtype=float)
        xb = np.array([e.get(m, np.nan) for e in b], dtype=float)
        paired[m] = {name_a: describe(xa), name_b: describe(xb), "diff_b_minus_a": describe(xb - xa)}
    for ph in ("pregrasp", "descend", "lift"):
        xa = np.array([e["ee_err_mm"][ph] if "ee_err_mm" in e else np.nan for e in a])
        xb = np.array([e["ee_err_mm"][ph] if "ee_err_mm" in e else np.nan for e in b])
        paired[f"ee_err_mm.{ph}"] = {name_a: describe(xa), name_b: describe(xb), "diff_b_minus_a": describe(xb - xa)}
    discordant = [{"index": ea["index"], "pose": ea["pose"], name_a: fa[i], name_b: fb[i],
                   f"slip_mm.{name_a}": ea.get("slip_mm"), f"slip_mm.{name_b}": eb.get("slip_mm")}
                  for i, (ea, eb) in enumerate(zip(a, b)) if ea["success"] != eb["success"]]
    return {
        "schema": "xsim-compare/v1",
        "a": name_a,
        "b": name_b,
        "n": len(a),
        "success": {name_a: wilson(int(sa.sum()), len(a)), name_b: wilson(int(sb.sum()), len(b))},
        "held": {name_a: wilson(int(ha.sum()), len(a)), name_b: wilson(int(hb.sum()), len(b)),
                 "agreement_rate": float(np.mean(ha == hb)),
                 "mcnemar_p": mcnemar_exact(int(np.sum(ha & ~hb)), int(np.sum(~ha & hb)))},
        "agreement": {"both_success": both, f"only_{name_a}": only_a, f"only_{name_b}": only_b,
                      "both_fail": neither, "agreement_rate": (both + neither) / len(a),
                      "mcnemar_p": mcnemar_exact(only_a, only_b)},
        "outcome_crosstab": {f"{k[0]} | {k[1]}": v for k, v in sorted(cross.items())},
        "paired_metrics": paired,
        "discordant": discordant,
    }


def plot(a: list[dict], b: list[dict], name_a: str, name_b: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    # 1) Outcome agreement over the task region.
    ax = axes[0]
    cats = {"both success": ("#4c72b0", "o"), f"only {name_a}": ("#dd8452", "s"), f"only {name_b}": ("#c44e52", "D"),
            "both fail": ("#222222", "x")}
    for label, (color, marker) in cats.items():
        pts = []
        for ea, eb in zip(a, b):
            key = ("both success" if ea["success"] and eb["success"] else f"only {name_a}" if ea["success"]
                   else f"only {name_b}" if eb["success"] else "both fail")
            if key == label:
                pts.append(ea["pose"][:2])
        if pts:
            pts = np.array(pts)
            ax.scatter(pts[:, 1], pts[:, 0], c=color, marker=marker, s=22, label=f"{label} ({len(pts)})")
    ax.set_xlabel("cube y (m)")
    ax.set_ylabel("cube x (m)")
    ax.invert_xaxis()
    ax.set_aspect("equal")
    ax.set_title("Grasp outcome, same poses")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.18), ncol=2)

    # 2) Slip of the cube in the grasp during lift + hold.
    ax = axes[1]
    for e_list, name, color in ((a, name_a, "#4c72b0"), (b, name_b, "#c44e52")):
        x = np.array([e["slip_mm"] for e in e_list if "slip_mm" in e])
        ax.hist(np.clip(x, 1e-2, None), bins=np.logspace(-2, 2, 41), alpha=0.6, color=color, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("cube displacement in the hand frame, close -> end (mm)")
    ax.set_ylabel("episodes")
    ax.set_title("Cube slip in grasp")
    ax.legend()

    # 3) Rotation of the cube in the hand during lift + hold.
    ax = axes[2]
    for e_list, name, color in ((a, name_a, "#4c72b0"), (b, name_b, "#c44e52")):
        x = np.array([e["rot_in_hand_deg"] for e in e_list if "rot_in_hand_deg" in e])
        ax.hist(np.clip(x, 1e-3, None), bins=np.logspace(-3, 2.3, 43), alpha=0.6, color=color, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("cube rotation in the hand frame, close -> end (deg)")
    ax.set_title("Cube rotation in grasp")
    ax.legend()

    # 4) Arm tracking error at phase ends (same commands, so this is actuation + load).
    ax = axes[3]
    phases = ("pregrasp", "descend", "lift")
    data, labels, colors = [], [], []
    for ph in phases:
        for e_list, name, color in ((a, name_a, "#4c72b0"), (b, name_b, "#c44e52")):
            data.append([e["ee_err_mm"][ph] for e in e_list if "ee_err_mm" in e])
            labels.append(f"{ph}\n{name}")
            colors.append(color)
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.6, showfliers=False)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.6)
    ax.set_ylabel("TCP error vs commanded (mm)")
    ax.set_title("Arm tracking at phase ends")
    ax.tick_params(axis="x", labelsize=7)
    fig.suptitle(f"X1: {name_a} vs {name_b}, n={len(a)} paired poses")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def markdown(s: dict) -> str:
    a, b = s["a"], s["b"]
    sa, sb, ag = s["success"][a], s["success"][b], s["agreement"]
    pm = s["paired_metrics"]

    def row(label, key, fmt="{:.2f}"):
        x, y, d = pm[key][a], pm[key][b], pm[key]["diff_b_minus_a"]
        return (f"| {label} | {fmt.format(x['p50'])} / {fmt.format(x['p95'])} | {fmt.format(y['p50'])} / "
                f"{fmt.format(y['p95'])} | {fmt.format(d['mean'])} |")

    lines = [
        f"| | {a} | {b} |",
        "| :--- | ---: | ---: |",
        f"| success | {sa['k']}/{sa['n']} = {sa['p']:.1%} (95% CI {sa['lo']:.1%}-{sa['hi']:.1%}) | "
        f"{sb['k']}/{sb['n']} = {sb['p']:.1%} (95% CI {sb['lo']:.1%}-{sb['hi']:.1%}) |",
        "",
        f"Same-pose agreement: both succeed {ag['both_success']}, only {a} {ag[f'only_{a}']}, only {b} "
        f"{ag[f'only_{b}']}, both fail {ag['both_fail']} (agreement {ag['agreement_rate']:.1%}, exact McNemar "
        f"p = {ag['mcnemar_p']:.3g}).",
        "",
        f"Cube still up at the end regardless of how it sits in the hand ('held'): {a} "
        f"{s['held'][a]['k']}/{s['held'][a]['n']}, {b} {s['held'][b]['k']}/{s['held'][b]['n']} "
        f"(agreement {s['held']['agreement_rate']:.1%}, McNemar p = {s['held']['mcnemar_p']:.3g}).",
        "",
        f"| metric (p50 / p95) | {a} | {b} | mean paired diff ({b} - {a}) |",
        "| :--- | ---: | ---: | ---: |",
        row("TCP error at pregrasp (mm)", "ee_err_mm.pregrasp"),
        row("TCP error at grasp (mm)", "ee_err_mm.descend"),
        row("TCP error at lift (mm)", "ee_err_mm.lift"),
        row("cube slip in grasp (mm)", "slip_mm"),
        row("cube rotation in grasp (deg)", "rot_in_hand_deg"),
        row("lift height (mm)", "lift_mm", "{:.1f}"),
        row("cube push before grasp (mm)", "push_mm", "{:.3f}"),
        row("cube rest height after settle (mm)", "cube_z0_mm", "{:.3f}"),
        row("finger gap at end (mm)", "finger_gap_end_mm"),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--a", default=None, help="run folder A (default results/x1/<tag>/mujoco)")
    ap.add_argument("--b", default=None, help="run folder B (default results/x1/<tag>/isaac)")
    ap.add_argument("--name-a", default="mujoco")
    ap.add_argument("--name-b", default="isaac")
    ap.add_argument("--out", default=None, help="default results/x1/<tag>/compare_<a>_<b>")
    args = ap.parse_args(argv)
    pa = Path(args.a) if args.a else RESULTS_DIR / "x1" / args.tag / "mujoco"
    pb = Path(args.b) if args.b else RESULTS_DIR / "x1" / args.tag / "isaac"
    out = Path(args.out) if args.out else RESULTS_DIR / "x1" / args.tag / f"compare_{args.name_a}_{args.name_b}"
    a, b = load(pa), load(pb)
    ca, cb = run_conditions(pa), run_conditions(pb)
    check_paired(ca, cb)
    s = compare(a, b, args.name_a, args.name_b)
    s["conditions"] = {args.name_a: ca, args.name_b: cb}
    s["inputs"] = {"a": pa.resolve().relative_to(RESULTS_DIR.parent).as_posix(),
                   "b": pb.resolve().relative_to(RESULTS_DIR.parent).as_posix()}
    write_json(out / "summary.json", s)
    (out / "table.md").write_text(markdown(s), encoding="utf-8", newline="\n")
    plot(a, b, args.name_a, args.name_b, out / "compare.png")
    print(markdown(s))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
