import json

import pytest

from xsim_bench.experiments.a1_plot import plot
from xsim_bench.paths import RESULTS_DIR

pytest.importorskip("matplotlib")


def test_a1_plot_from_committed_summary(tmp_path):
    summary = json.loads((RESULTS_DIR / "a1" / "20261126" / "summary.json").read_text(encoding="utf-8"))
    stiff = [r for r in summary["rows"] if r["group"] == "drive stiffness (N*m/rad)"]
    assert len(stiff) == 7
    # The converted gains are the MJCF gains times 180/pi; the fix-ups restore them.
    for r in stiff:
        assert r["runtime_before"] / r["expected"] == pytest.approx(57.2958, rel=1e-4)
        assert r["runtime_after"] == pytest.approx(r["expected"], rel=1e-6)
    out = plot(summary, tmp_path / "a1.png")
    assert out.is_file() and out.stat().st_size > 10_000
