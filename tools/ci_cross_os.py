"""Compare R1 runs from the CI matrix with the committed reference run (stdlib only).

Usage: python tools/ci_cross_os.py <artifact_dir> <reference_summary.json>

Each run directory holds summary.json and, if available, episodes.jsonl and manifest.json. Prints a
Markdown report: run digests and CPUs, and per episode whether the commanded plan, the trajectory and
the outcome match the reference and how far the metrics moved. Fails only if the runs were not the
same experiment (n, seed, task or poses differ) or if a run disagrees beyond tolerance: any episode outcome
differs, or any metric moves by more than TOL. Bitwise differences across machines are reported, not failed:
neither MuJoCo nor NumPy/OpenBLAS promises bitwise equality across CPUs, operating systems and builds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

KEYS = ("n", "seed", "task_digest", "poses_sha256")
NOT_METRICS = {"index", "pose", "grasp_yaw", "wall_s", "control_steps"}
TOL = 1e-6  # largest metric difference accepted between machines (mm, deg, m/s); observed so far: < 1e-11


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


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
    pairs = list(zip(ref, other))
    def same(key):
        if not all(key in a and key in b for a, b in pairs):
            return None
        return sum(a[key] == b[key] for a, b in pairs)

    worst, worst_key = 0.0, "-"
    for a, b in pairs:
        ma, mb = numeric(a), numeric(b)
        for k in ma.keys() & mb.keys():
            d = abs(ma[k] - mb[k])
            if d > worst:
                worst, worst_key = d, k
    return {
        "n": len(pairs),
        "same_plan": same("plan_sha256"),
        "same_init": same("init_sha256"),
        "same_traj": same("traj_sha256"),
        "same_outcome": sum(a["success"] == b["success"] and a["failure"] == b["failure"] for a, b in pairs),
        "max_abs_diff": worst,
        "max_abs_diff_metric": worst_key,
    }


def main(argv: list[str]) -> int:
    art, ref_path = Path(argv[0]), Path(argv[1])
    dirs = {"reference (" + ref_path.parent.parent.name + ")": ref_path.parent}
    dirs.update({p.parent.name: p.parent for p in sorted(art.glob("*/summary.json"))})
    if len(dirs) < 3:
        print(f"expected 2 CI summaries under {art}, found {len(dirs) - 1}")
        return 1
    runs = {name: read_json(d / "summary.json") for name, d in dirs.items()}
    episodes = {name: load_episodes(d) for name, d in dirs.items()}
    cpus = {}
    for name, d in dirs.items():
        host = (read_json(d / "manifest.json") or {}).get("host") or {}
        arch = ", ".join(b.get("architecture") or "?" for b in host.get("blas") or [])
        cpus[name] = (host.get("cpu") or "-") + (f" (BLAS {arch})" if arch else "")
    ref_name = next(iter(runs))
    ref = runs[ref_name]
    mismatched = [name for name, s in runs.items() if any(s.get(k) != ref.get(k) for k in KEYS)]
    beyond_tol = []

    print("### R1 run digest across machines\n")
    print("| run | CPU | success | run digest | same as reference | episodes: same plan | same initial state "
          "| same trajectory | same outcome | max abs metric diff |")
    print("| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
    for name, s in runs.items():
        same = "yes" if s["run_digest"] == ref["run_digest"] else "**no**"
        cols = ["-"] * 5
        if name != ref_name and episodes[name] is not None and episodes[ref_name] is not None:
            d = episode_diff(episodes[ref_name], episodes[name])
            if d["same_outcome"] != d["n"] or d["max_abs_diff"] > TOL:
                beyond_tol.append(name)
            frac = [("-" if d[k] is None else f"{d[k]}/{d['n']}") for k in ("same_plan", "same_init", "same_traj")]
            cols = frac + [f"{d['same_outcome']}/{d['n']}", f"{d['max_abs_diff']:.2e} ({d['max_abs_diff_metric']})"]
        print(f"| {name} | {cpus[name] or '-'} | {s['success']['k']}/{s['success']['n']} "
              f"| `{s['run_digest'][:16]}` | {same} | " + " | ".join(cols) + " |")
    digests = {s["run_digest"] for s in runs.values()}
    print(f"\nn = {ref['n']}, seed = {ref['seed']}. Distinct digests: {len(digests)} of {len(runs)} runs. "
          "Metric units as recorded (mm, deg, m/s).")
    if mismatched:
        print(f"\nNot the same experiment ({', '.join(KEYS)} differ): {', '.join(mismatched)}")
        return 1
    if beyond_tol:
        print(f"\nOutcome or metric differs beyond tolerance {TOL:g}: {', '.join(beyond_tol)}")
        return 1
    print(f"\nAll runs agree on every outcome and within {TOL:g} on every metric.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
