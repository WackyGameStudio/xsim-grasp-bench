"""Compare R1 run digests from the CI matrix with the committed reference run (stdlib only).

Usage: python tools/ci_cross_os.py <artifact_dir> <reference_summary.json>

Prints a Markdown table. Fails only if the runs were not the same experiment (n, seed, task or poses
differ). Digest differences across OSes are reported, not failed: MuJoCo does not promise bitwise
equality across platforms and builds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

KEYS = ("n", "seed", "task_digest", "poses_sha256")


def main(argv: list[str]) -> int:
    art, ref_path = Path(argv[0]), Path(argv[1])
    runs = {"reference (" + ref_path.parent.parent.name + ")": json.loads(ref_path.read_text(encoding="utf-8"))}
    for p in sorted(art.glob("*/summary.json")):
        runs[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
    if len(runs) < 3:
        print(f"expected 2 CI summaries under {art}, found {len(runs) - 1}")
        return 1
    ref = next(iter(runs.values()))
    mismatched = [name for name, s in runs.items() if any(s.get(k) != ref.get(k) for k in KEYS)]
    print("### R1 run digest across platforms\n")
    print("| run | n | seed | success | run digest | same as reference |")
    print("| :--- | ---: | ---: | ---: | :--- | :--- |")
    for name, s in runs.items():
        same = "yes" if s["run_digest"] == ref["run_digest"] else "**no**"
        print(f"| {name} | {s['n']} | {s['seed']} | {s['success']['k']}/{s['success']['n']} "
              f"| `{s['run_digest'][:16]}` | {same} |")
    digests = {s["run_digest"] for s in runs.values()}
    print(f"\nDistinct digests: {len(digests)} of {len(runs)} runs.")
    if mismatched:
        print(f"\nNot the same experiment ({', '.join(KEYS)} differ): {', '.join(mismatched)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
