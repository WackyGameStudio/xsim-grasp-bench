import math

import pytest

from xsim_bench.stats import describe, mcnemar_exact, wilson


def test_wilson_known_values():
    w = wilson(194, 200)
    assert w["p"] == pytest.approx(0.97)
    # Reference: Wilson 95% interval for 194/200 = (0.9361, 0.9862)
    assert w["lo"] == pytest.approx(0.9361, abs=1e-4)
    assert w["hi"] == pytest.approx(0.9862, abs=1e-4)
    assert wilson(0, 0)["p"] is None
    w = wilson(20, 20)
    assert w["hi"] == 1.0 and w["lo"] == pytest.approx(0.8389, abs=1e-4)


def test_mcnemar_exact():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 6) == pytest.approx(2 / 2**6)
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(1, 9) == pytest.approx(2 * (1 + 10) / 2**10)


def test_describe_ignores_missing():
    d = describe([1.0, None, 3.0, math.nan])
    assert d["n"] == 2 and d["mean"] == 2.0 and d["max"] == 3.0
    assert describe([])["n"] == 0
