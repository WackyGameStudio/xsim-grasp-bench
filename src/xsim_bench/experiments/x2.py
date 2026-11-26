"""X2: where do the simulators diverge? Success rate over a friction x cube-mass grid, same poses in every cell.

Run (MuJoCo):    uv run python -m xsim_bench.experiments.x2 --backend mujoco
Run (Isaac Sim): <isaac python> tools/isaac_entry.py x2 --backend isaac
Plot both:       uv run python -m xsim_bench.experiments.x2 --plot
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
from collections import Counter
from dataclasses import replace

import numpy as np

from ..manifest import build_manifest, git_state, write_json
from ..paths import RESULTS_DIR
from ..robot import PANDA_MJCF
from ..stats import describe, wilson
from ..task import TaskSpec
from .x1 import run_backend

FRICTIONS = (0.5, 1.0, 1.5)
MASSES = (0.05, 0.1, 0.2, 0.4)


def run(backend: str, n: int, seed: int, tag: str) -> dict:
    git_at_start = git_state()
    base = TaskSpec()
    out = RESULTS_DIR / "x2" / tag / backend
    out.mkdir(parents=True, exist_ok=True)
    cells, versions, settings = [], None, None
    for mu in FRICTIONS:
        for mass in MASSES:
            spec = replace(base, friction=mu, cube_mass=mass)
            be, episodes, timing = run_backend(backend, n, seed, spec, progress=False)
            versions, settings = be.versions(), be.settings()
            if hasattr(be, "close"):
                be.close()
            k = sum(e["success"] for e in episodes)
            cells.append({"friction": mu, "mass": mass, "success": wilson(k, n),
                          "held": wilson(sum(bool(e.get("held")) for e in episodes), n),
                          "rot_in_hand_deg": describe(e.get("rot_in_hand_deg") for e in episodes),
                          "failures": dict(Counter(e["failure"] for e in episodes if not e["success"])),
                          "slip_mm": describe(e.get("slip_mm") for e in episodes),
                          "outcomes": [bool(e["success"]) for e in episodes],
                          "physics_steps_per_s": timing["physics_steps_per_s"]})
            print(f"  [{backend}] mu {mu} mass {mass}: {k}/{n}", flush=True)
            with open(out / "cells.partial.jsonl", "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(cells[-1]) + "\n")
    summary = {"schema": "xsim-x2/v1", "backend": backend, "n_per_cell": n, "seed": seed,
               "frictions": list(FRICTIONS), "masses": list(MASSES), "cells": cells}
    write_json(out / "summary.json", summary)
    manifest = build_manifest("x2", {"backend": backend, "n_per_cell": n, "seed": seed, "base_task": base.to_dict()},
                              {"panda_mjcf": PANDA_MJCF}, versions)
    manifest["simulator_settings"] = settings
    manifest["git_at_start"] = git_at_start
    write_json(out / "manifest.json", manifest)
    (out / "cells.partial.jsonl").unlink(missing_ok=True)
    return summary


def plot(tag: str, backends=("mujoco", "isaac")) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {}
    for b in backends:
        p = RESULTS_DIR / "x2" / tag / b / "summary.json"
        if p.exists():
            data[b] = json.loads(p.read_text(encoding="utf-8"))
    if len(data) < 1:
        raise SystemExit("no X2 results")
    names = list(data)
    grids = {}
    for b, s in data.items():
        g = np.full((len(s["frictions"]), len(s["masses"])), np.nan)
        for c in s["cells"]:
            g[s["frictions"].index(c["friction"]), s["masses"].index(c["mass"])] = c["success"]["p"]
        grids[b] = g
    s0 = data[names[0]]
    panels = names + (["difference"] if len(names) == 2 else [])
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.8))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, panels):
        if name == "difference":
            g = grids[names[1]] - grids[names[0]]
            im = ax.imshow(g, cmap="coolwarm", vmin=-1, vmax=1, origin="lower")
            ax.set_title(f"{names[1]} - {names[0]}")
        else:
            g = grids[name]
            im = ax.imshow(g, cmap="viridis", vmin=0, vmax=1, origin="lower")
            ax.set_title(f"{name}: success rate")
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                dark = name != "difference" and g[i, j] < 0.6
                ax.text(j, i, f"{g[i, j]:+.2f}" if name == "difference" else f"{g[i, j]:.2f}",
                        ha="center", va="center", color="w" if dark else "k", fontsize=9)
        ax.set_xticks(range(len(s0["masses"])), [f"{m:g}" for m in s0["masses"]])
        ax.set_yticks(range(len(s0["frictions"])), [f"{f:g}" for f in s0["frictions"]])
        ax.set_xlabel("cube mass (kg)")
        ax.set_ylabel("friction")
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle(f"X2: success over friction x mass, n={s0['n_per_cell']} same poses per cell")
    out = RESULTS_DIR / "x2" / tag / "x2_grid.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=("mujoco", "isaac"))
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default=_dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args(argv)
    if args.plot:
        plot(args.tag)
        return
    if not args.backend:
        ap.error("--backend is required unless --plot")
    s = run(args.backend, args.n, args.seed, args.tag)
    print(f"X2 {args.backend}: " + ", ".join(f"mu {c['friction']}/m {c['mass']}: {c['success']['p']:.2f}"
                                             for c in s["cells"]))


if __name__ == "__main__":
    main()
