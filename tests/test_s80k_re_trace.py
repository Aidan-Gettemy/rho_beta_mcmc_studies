import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))
import s80k_re_trace as T  # noqa: E402


def test_aggregate_is_the_per_iteration_statistic_over_the_chains_and_ignores_nan():
    a = np.array([[1.0, 2.0, 3.0], [3.0, np.nan, 5.0], [2.0, 4.0, 4.0]])
    s = T.aggregate(a)
    assert np.allclose(s["mean"], [2.0, 3.0, 4.0]) and np.allclose(s["median"], [2.0, 3.0, 4.0])
    assert np.allclose(s["min"], [1.0, 2.0, 3.0]) and np.allclose(s["max"], [3.0, 4.0, 5.0])
    assert np.all(s["p10"] <= s["median"]) and np.all(s["median"] <= s["p90"])


def test_aggregate_refuses_traces_without_any_finite_value():
    with pytest.raises(ValueError):
        T.aggregate(np.full((3, 5), np.nan))
