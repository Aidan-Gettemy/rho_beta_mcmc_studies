import numpy as np
from experiments.iact_ess import autocov_chains, iact


def ar1(M, N, phi, rng):
    x = np.zeros((M, N, len(phi)))
    x[:, 0] = rng.standard_normal((M, len(phi)))
    for t in range(1, N):
        x[:, t] = phi * x[:, t - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal((M, len(phi)))
    return x


def test_fft_matches_direct():
    x = ar1(4, 500, np.array([0.9, 0.5, 0.2]), np.random.default_rng(0))
    a = autocov_chains(x, 60, "direct")
    b = autocov_chains(x, 60, "fft", block=2)
    assert np.abs(a - b).max() < 1e-12


def test_tau_ar1():
    rng = np.random.default_rng(1)
    phi = np.array([0.9, 0.5])
    D = 20
    x = ar1(64, 4000, phi, rng)
    r = iact(x, D, K=600)
    true = D * (1 + phi) / (1 - phi)
    assert abs(r["tau_iter"] - true.max()) < 0.15 * true.max()
    assert r["window_reached"] and r["long_enough"]
    assert abs(r["ess"] - 64 * 4000 * D / true.max()) < 0.2 * r["ess"]


def test_independent_samples_are_floored_at_spacing():
    x = np.random.default_rng(2).standard_normal((16, 2000, 3))
    r = iact(x, 50, K=100)
    assert 0.7 * 50 < r["tau_iter"] < 1.6 * 50 and not r["resolved"]
