"""Checks for the Example-2 MSM study (brho/msmex2.py, docs/ex2_msm_experiment.md) and the banded solver option."""
import functools
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brho import msmex2 as X  # noqa: E402
from brho.fv import Permeameter  # noqa: E402


@functools.lru_cache(maxsize=None)
def _G():
    return X.GlobalSetup()


@functools.lru_cache(maxsize=None)
def _D():
    return X.Ex2Data(_G())


def test_banded_solver_matches_splu():
    rng = np.random.default_rng(3)
    for shape in ((32, 32), (17, 9), (6, 5, 4)):
        for bc in ("influx", "dirichlet"):
            K = np.exp(rng.standard_normal(int(np.prod(shape))))
            p_b = Permeameter(shape, solver="banded", bc=bc).solve(K)
            p_s = Permeameter(shape, solver="splu", bc=bc).solve(K)
            assert np.abs(p_b - p_s).max() < 1e-10 * max(1.0, np.abs(p_s).max()), (shape, bc)


def test_global_kle_and_data():
    G, D = _G(), _D()
    assert G.T.shape == (1024, 64) and G.phys.solver == "banded"
    assert 0.975 < G.energy < 0.981                      # 97.80% (paper's discrete KLE: 97.87%)
    assert D.n_obs == 512
    assert abs(D.relerr_truth / D.eps - 1) < 0.2          # noise at the likelihood's scale
    assert np.allclose(D.theta_true, np.random.default_rng(2029).standard_normal(64))


def test_msm_bases():
    G = _G()
    for b, ld, rank in ((2, 16, 57), (4, 4, 51)):
        B = X.MsmBasis(G, b, ld)
        assert B.p == 64 and B.B.shape == (64, 64)
        assert B.rank == rank, (b, B.rank)                # guard: the study design assumes these ranks
        for i, cells in enumerate(B.sub_cells):           # local modes live on their own subdomain only
            other = np.setdiff1d(np.arange(G.N), cells)
            assert np.all(B.E[np.ix_(other, np.arange(i * ld, (i + 1) * ld))] == 0)
        c = np.random.default_rng(0).standard_normal(64)
        assert np.allclose(G.T @ B.theta(c), G.T @ G.Tpinv @ (B.E @ c))   # theta = B c is the L2 projection


def test_scan_groups():
    G = _G()
    assert X.Arm("ga", G).ng == 1 and X.Arm("g1", G).ng == 64
    assert X.Arm("m2_a", G).ng == 1 and len(X.Arm("m4_a", G).groups[0]) == 64
    a = X.Arm("m4_s", G)
    assert a.ng == 16 and all(len(g) == 4 for g in a.groups)
    assert [int(g[0]) for g in X.Arm("m2_1", G).groups] == list(range(64))   # subdomain-major, eigen order inside
    assert np.array_equal(X.Arm("m2_s", G).groups[1], np.arange(16, 32))
    for name, bs in (("gb16", 16), ("gb4", 4)):                                  # global blocks, eigenvalue order
        a = X.Arm(name, G)
        assert a.ng == 64 // bs and all(np.array_equal(g, np.arange(i * bs, (i + 1) * bs)) for i, g in enumerate(a.groups))


def test_frozen_step():
    s = [np.full(10, 0.2), np.r_[np.full(7, 1.0), np.full(3, 0.4)], np.full(10, 0.3)]
    beta, per = X.frozen_step(s)
    assert np.allclose(per, [0.2, 0.4, 0.3]) and np.isclose(beta, 0.3)


def test_chain_extension_is_bit_identical():
    G, D = _G(), _D()
    for name in ("g1", "m4_s"):
        arm = X.Arm(name, G)
        d1, d2 = tempfile.mkdtemp(), tempfile.mkdtemp()
        try:
            X.Chain(arm, D, d1, 7, 3, 0.3, save_every=10).run_to(600, seg_len=200)
            X.Chain(arm, D, d2, 7, 3, 0.3, save_every=10).run_to(300, seg_len=100)
            X.Chain(arm, D, d2, 7, 3, 0.3, save_every=10).run_to(600, seg_len=200)   # new object: from checkpoint
            a, b = X.load_chain(d1), X.load_chain(d2)
            assert set(a) == set(b)
            for k in a:
                assert np.array_equal(a[k], b[k]), (name, k)
            try:
                X.Chain(arm, D, d2, 7, 3, 0.31, save_every=10)
                raise AssertionError("a changed beta must be refused")
            except ValueError:
                pass
        finally:
            shutil.rmtree(d1); shutil.rmtree(d2)
