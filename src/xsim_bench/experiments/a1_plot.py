"""A1 figure from a saved summary: arm drive gains read back from PhysX (as converted / fixed) against the MJCF,
and the two dynamic checks per joint against MuJoCo.

    uv run python -m xsim_bench.experiments.a1_plot --tag 20261126     # -> results/a1/<tag>/a1_audit.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..paths import RESULTS_DIR

COLORS = {"mujoco": "#4c72b0", "isaac_before": "#e1a24a", "isaac_after": "#c44e52"}
LABELS = {"mujoco": "MuJoCo / MJCF", "isaac_before": "Isaac, as converted", "isaac_after": "Isaac, after fix-ups"}


def plot(summary: dict, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary["rows"]
    stiff = [r for r in rows if r["group"] == "drive stiffness (N*m/rad)"]
    joints = [r["item"].replace("joint", "j") for r in stiff]
    x = np.arange(len(joints))
    w = 0.27
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))

    ax = axes[0]
    series = (("mujoco", "expected"), ("isaac_before", "runtime_before"), ("isaac_after", "runtime_after"))
    for k, (name, field) in enumerate(series):
        ax.bar(x + (k - 1) * w, [float(r[field]) for r in stiff], w, color=COLORS[name], label=LABELS[name])
    ax.set_yscale("log")
    ax.set_ylim(1e3, 3e6)
    ax.set_xticks(x, joints)
    ax.set_ylabel("drive stiffness (N·m/rad), log scale")
    ax.set_title("Arm drive stiffness read back from PhysX")
    ratio = float(stiff[0]["runtime_before"]) / float(stiff[0]["expected"])
    ax.annotate(f"×{ratio:.1f} (= 180/π)", (x[0], float(stiff[0]["runtime_before"])), xytext=(0, 5), textcoords="offset points",
                ha="center", fontsize=9, color=COLORS["isaac_before"], fontweight="bold")
    fingers = [r for r in rows if r["group"] == "drive stiffness (N/m)"]
    if fingers:
        ax.set_xlabel(f"fingers: {fingers[0]['runtime_before']:.0f} → {fingers[0]['runtime_after']:.0f} N/m "
                      "(tendon actuator not converted)", fontsize=9)
    ax.legend(fontsize=8.5, loc="upper right", ncols=3)

    dyn = summary["dynamics"]
    checks = (("hold_home_err_rad", "hold_home_max_abs_mrad", "Hold home pose 1 s: joint error (gravity sag)"),
              ("step_j4_err_rad", "step_j4_max_abs_mrad", "joint4 +0.3 rad step: joint error after 1 s"))
    for ax, (key, max_key, title) in zip(axes[1:], checks):
        top = 0.0
        for k, name in enumerate(("mujoco", "isaac_before", "isaac_after")):
            values = np.abs(np.asarray(dyn[name][key], dtype=float)) * 1e3
            top = max(top, float(values.max()))
            ax.bar(x + (k - 1) * w, values, w, color=COLORS[name], label=f"{LABELS[name].split(' /')[0]}: max {dyn[name][max_key]:.2f}")
        ax.set_ylim(0.0, top * 1.45)
        ax.set_xticks(x, joints)
        ax.set_ylabel("|joint error| (mrad)")
        ax.set_title(title)
        ax.legend(fontsize=8.5)
    verdicts = summary.get("verdicts", {})
    fig.suptitle(f"A1: MJCF → USD conversion audit ({len(rows)} items: match {verdicts.get('match', 0)}, "
                 f"fixed {verdicts.get('fixed', 0)}, mismatch {verdicts.get('mismatch', 0)})", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args(argv)
    folder = RESULTS_DIR / "a1" / args.tag
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    print(plot(summary, folder / "a1_audit.png"))


if __name__ == "__main__":
    main()
