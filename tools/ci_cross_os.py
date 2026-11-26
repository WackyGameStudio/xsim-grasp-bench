"""Compare R1 runs from the CI matrix with the committed reference run (stdlib only).

Usage: python tools/ci_cross_os.py <artifact_dir> <reference_summary.json>

Each run directory holds summary.json and, if available, episodes.jsonl. Prints a Markdown report:
run digests, and per episode whether the trajectory hash and outcome match the reference and how far
the metrics moved. Fails only if the runs were not the same experiment (n, seed, task or poses differ).
Digest differences across OSes are reported, not failed: MuJoCo does not promise bitwise equality
across platforms and builds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

KEYS = ("n", "seed", "task_digest", "poses_sha256")
NOT_METRICS = {"index", "pose", "grasp_yaw", "wall_s", "control_steps"}


def load_episodes(run_dir: Path) -> list[dict] | None:
    p = run_dir / "episodes.jsonl"
    if not p.exists():
        return None
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def numeric(e: dict, prefix: str = "") -> dict[str, float]:
    out = {}
    for k, v in e.items():
        if k in NOT_METRICS:
            continue
        if isinstance(v, dict):
            out.update(numeric(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[prefix + k] = float(v)
    return out


def episode_diff(ref: list[dict], other: list[dict]) -> dict:
    same_hash = sum(a.get("traj_sha256") == b.get("traj_sha256") for a, b in zip(ref, other))
    same_outcome = sum(a["success"] == b["success"] and a["failure"] == b["failure"] for a, b in zip(ref, other))
    worst, worst_key = 0.0, "-"
    for a, b in zip(ref, other):
        ma, mb = numeric(a), numeric(b)
        for k in ma.keys() & mb.keys():
            d = abs(ma[k] - mb[k])
            if d > worst:
                worst, worst_key = d, k
    return {"n": min(len(ref), len(other)), "same_hash": same_hash, "same_outcome": same_outcome,
            "max_abs_diff": worst, "max_abs_diff_metric": worst_key}


def main(argv: list[str]) -> int:
    art, ref_path = Path(argv[0]), Path(argv[1])
    dirs = {"reference (" + ref_path.parent.parent.name + ")": ref_path.parent}
    dirs.update({p.parent.name: p.parent for p in sorted(art.glob("*/summary.json"))})
    if len(dirs) < 3:
        print(f"expected 2 CI summaries under {art}, found {len(dirs) - 1}")
        return 1
    runs = {name: json.loads((d / "summary.json").read_text(encoding="utf-8")) for name, d in dirs.items()}
    episodes = {name: load_episodes(d) for name, d in dirs.items()}
    ref_name = next(iter(runs))
    ref = runs[ref_name]
    mismatched = [name for name, s in runs.items() if any(s.get(k) != ref.get(k) for k in KEYS)]

    print("### R1 run digest across platforms\n")
    print("| run | n | seed | success | run digest | same as reference | episodes: same hash | same outcome "
          "| max abs metric diff |")
    print("| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | :--- |")
    for name, s in runs.items():
        same = "yes" if s["run_digest"] == ref["run_digest"] else "**no**"
        cols = ["-", "-", "-"]
        if name != ref_name and episodes[name] is not None and episodes[ref_name] is not None:
            d = episode_diff(episodes[ref_name], episodes[name])
            cols = [f"{d['same_hash']}/{d['n']}", f"{d['same_outcome']}/{d['n']}",
                    f"{d['max_abs_diff']:.2e} ({d['max_abs_diff_metric']})"]
        print(f"| {name} | {s['n']} | {s['seed']} | {s['success']['k']}/{s['success']['n']} "
              f"| `{s['run_digest'][:16]}` | {same} | " + " | ".join(cols) + " |")
    digests = {s["run_digest"] for s in runs.values()}
    print(f"\nDistinct digests: {len(digests)} of {len(runs)} runs. Metric units as recorded (mm, deg, m/s).")
    if mismatched:
        print(f"\nNot the same experiment ({', '.join(KEYS)} differ): {', '.join(mismatched)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
