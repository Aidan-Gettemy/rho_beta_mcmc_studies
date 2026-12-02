import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))
import s80k_rho_acc as T  # noqa: E402


def test_per_iteration_expands_the_records_and_rho_is_exp_075_w():
    ch = dict(start=np.array([0, 3, 4]), count=np.array([3, 1, 3]), w=np.array([0.0, 1.0, -2.0]))
    assert np.allclose(T.per_iteration(ch), [0, 0, 0, 1, -2, -2, -2])
    assert np.allclose(T.rho_of_w([0.0, 1.0]), [1.0, np.exp(0.75)])


def test_window_stats_acceptance_split_and_rho_median():
    n = 200
    acc = np.zeros(n); acc[::2] = 1                       # 50 % overall
    kind = np.zeros(n, int); kind[100:] = 1
    w = np.zeros(n)
    c = dict(acc=acc, kind=kind, w=w)
    s = T.window_stats([c, c], 0, 200, stride=10)
    assert s["acceptance"]["all"] == 0.5 and s["acceptance"]["global_"] == 0.5 and s["acceptance"]["local"] == 0.5
    assert s["rho"]["median"] == 1.0 and s["rho"]["samples"] == 40
    s2 = T.window_stats([dict(acc=np.ones(50), kind=np.zeros(50, int), w=np.full(50, np.log(2) / 0.75))], 10, 50)
    assert s2["acceptance"]["local"] is None and abs(s2["rho"]["median"] - 2.0) < 1e-12
