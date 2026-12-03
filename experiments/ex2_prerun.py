"""
Pre-run checks of the Example-2 MSM study (docs/ex2_msm_experiment.md, section "Pre-run checks").  Writes
<out>/prerun.json and <out>/prerun.md:
  1. global KLE: energy at r = 64, eigenvalue gap at the cut, convergence of the eigenvalues in the quadrature size NQ
  2. data: noise level, relative error and Phi at the truth
  3. per partition (2x2, 4x4): local energy, ties at the cut, rank of Sigma_ms = B B^T, its spectrum, the prior
     variance of the projected field against the global one, and the part of the truth outside the range of B
  4. prior test (likelihood off): every arm's pCN scan leaves N(0, I) in its state invariant -> cov(theta) = I (global)
     or B B^T (MSM); step 0.9, one sample per full scan; the reference value is the Frobenius error of the same
     number of exact N(0, target) draws
  5. forward-solve timing: banded Cholesky against SuperLU

    python experiments/ex2_prerun.py --out runs/ex2_msm_2026-12/prerun
"""
import _common  # noqa: F401
import argparse
import json
import os
import sys
import time

import numpy as np

from brho import msmex2 as X  # noqa: E402
from brho.physics2d import Darcy2D  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prior-sweeps", type=int, default=5000, help="full scans per prior-test chain")
    ap.add_argument("--prior-chains", type=int, default=4)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    G = X.GlobalSetup()
    res = {}
    # 1
    G32 = X.GlobalSetup(nq=32)
    from brho.kle import build_kle
    k65 = build_kle(G.phys.points, G.phys.axes, "sqexp", dict(ell=list(X.ELL), sigma2=1.0), energy=X.KLE_ENERGY,
                    method="nystrom", nq=X.NQ, basis="canonical", r_max=65)
    lam65 = np.asarray(k65.lam)
    res["kle"] = dict(r=G.r, nq=G.nq, energy=G.energy, lam_1=float(G.lam[0]), lam_64=float(G.lam[-1]),
                      lam_64_over_65=float(lam65[63] / lam65[64]) if len(lam65) > 64 else None,
                      max_rel_diff_lam_nq32_vs_nq48=float(np.max(np.abs(G32.lam - G.lam) / G.lam)),
                      pointwise_var_min=float((G.T ** 2).sum(1).min()), pointwise_var_max=float((G.T ** 2).sum(1).max()))
    # 2
    D = X.Ex2Data(G)
    res["data"] = D.summary()
    # 3
    res["partitions"] = {}
    gvar = (G.T ** 2).sum(1)
    for b, ld in X.LOCAL_DIM.items():
        B = X.MsmBasis(G, b, ld)
        d = B.sigma_ms_eig
        V0 = np.linalg.eigh(B.B @ B.B.T)[1][:, ::-1][:, B.rank:]
        th_out = V0.T @ D.theta_true
        Tp = G.T @ B.B
        pvar = (Tp ** 2).sum(1)
        th_in = D.theta_true - V0 @ th_out
        _, rel_in = D.potential(G.T @ th_in)
        res["partitions"][f"{b}x{b}"] = dict(
            local_dim=ld, p=B.p, local_energy=float(np.mean(B.local_energy)), tie_at_cut=bool(any(B.tie_at_cut)),
            rank=B.rank, null_dim=G.r - B.rank, eig_max=float(d[0]), eig_min_kept=float(d[B.rank - 1]),
            eig_first_dropped=float(d[B.rank]) if B.rank < G.r else None, trace_over_r=float(d.sum() / G.r),
            prior_var_ratio_min=float((pvar / gvar).min()), prior_var_ratio_mean=float((pvar / gvar).mean()),
            prior_var_ratio_max=float((pvar / gvar).max()),
            truth_outside_range_norm=float(np.linalg.norm(th_out)),
            truth_outside_range_frac=float(np.linalg.norm(th_out) / np.linalg.norm(D.theta_true)),
            relerr_of_truth_projected_onto_range=float(rel_in))
    # 4
    res["prior_test"] = {}
    for name in X.ARMS:
        arm = X.Arm(name, G)
        ths = []
        for ch in range(a.prior_chains):
            rng = np.random.default_rng(np.random.SeedSequence([99, ch]))
            c = rng.standard_normal(arm.d)
            s = 0.9                       # large step: nearly independent sweeps, so the test is not mixing-limited
            keep = []
            for it in range(a.prior_sweeps * arm.ng):
                idx = arm.groups[it % arm.ng]
                c[idx] = np.sqrt(1 - s * s) * c[idx] + s * rng.standard_normal(len(idx))
                if (it + 1) % arm.ng == 0:
                    keep.append(arm.theta(c).copy())
            ths.append(np.asarray(keep))
        th = np.concatenate(ths)
        target = np.eye(G.r) if arm.basis is None else arm.basis.B @ arm.basis.B.T
        ref = rng.standard_normal((len(th), arm.d)) @ (np.eye(G.r) if arm.basis is None else arm.basis.B).T
        res["prior_test"][name] = dict(samples=int(len(th)),
                                       cov_rel_err_exact_draws=float(np.linalg.norm(np.cov(ref.T) - target) / np.linalg.norm(target)),
                                       cov_rel_err_frobenius=float(np.linalg.norm(np.cov(th.T) - target) / np.linalg.norm(target)),
                                       mean_abs_max=float(np.abs(th.mean(0)).max()))
    # 5
    K = np.exp(G.T @ D.theta_true)
    tim = {}
    for solver in ("banded", "splu"):
        P = Darcy2D(G.n, bc="dirichlet", solver=solver)
        P.solve(K)
        t = time.perf_counter()
        for _ in range(500):
            P.solve(K)
        tim[solver + "_ms"] = (time.perf_counter() - t) / 500 * 1e3
    tim["max_abs_diff"] = float(np.abs(Darcy2D(G.n, bc="dirichlet", solver="banded").solve(K)
                                       - Darcy2D(G.n, bc="dirichlet", solver="splu").solve(K)).max())
    res["solver"] = tim
    json.dump(res, open(os.path.join(a.out, "prerun.json"), "w"), indent=1)
    lines = ["# Example-2 MSM study: pre-run checks", ""]
    for k, v in res.items():
        lines.append(f"## {k}")
        lines.append("```")
        lines.append(json.dumps(v, indent=1))
        lines.append("```")
    open(os.path.join(a.out, "prerun.md"), "w").write("\n".join(lines) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
