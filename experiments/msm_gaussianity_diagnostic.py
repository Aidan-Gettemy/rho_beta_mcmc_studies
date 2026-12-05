"""
Cheap Gaussianity diagnostic for the covariance (precision) correction of MSM samples.

The global posterior is the MSM posterior times a Gaussian tilt,
    pi_g(theta) ~ pi_MSM(theta) * exp(-1/2 theta^T (I - Sigma^-1) theta),
so the precision correction (experiments/msm_precision_correction.py) is exact when the MSM posterior is
Gaussian, and its error comes from the non-Gaussianity of pi_MSM along the directions where the tilt is
large.  In the coordinates u = V_+^T theta, Sigma = diag(d_+) and the tilt is diagonal with weights
    tau_i = 1 - 1/d_i     (global prior precision minus multiscale prior precision).
For the k directions with the largest |tau_i| (and for all directions), this script reports the sample
skewness g1 = E[z^3] and excess kurtosis g2 = E[z^4] - 3 of the standardized u_i, and the same statistics
on each half of the chains (their difference is the Monte Carlo scale).  Both are 0 for a Gaussian.

    python experiments/msm_gaussianity_diagnostic.py --chains DIR --primal-dim 6 --save-every 50 --burn 50000 \
        --out reports/msm_precision_correction/d6_64chains
Writes OUT/gaussianity.json.  No forward solves.
"""
import _common  # noqa: F401
import argparse
import json
import os

import numpy as np

from brho.msm_local import MSMSetup


def moments(z):
    z = (z - z.mean(0)) / z.std(0)
    return (z ** 3).mean(0), (z ** 4).mean(0) - 3.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chains", required=True)
    ap.add_argument("--primal-dim", type=int, default=4, help="local modes per block; 0 = 95%% local energy")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--burn", type=int, default=50000)
    ap.add_argument("--top", type=int, default=8, help="number of largest-tilt directions reported")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    S = MSMSetup(primal_local_dim=(a.primal_dim or None))
    ms = S.primal
    Vp, d = ms.Vp, ms.d[:ms.r_plus]
    tau = 1.0 - 1.0 / d
    order = np.argsort(-np.abs(tau))
    top = order[:a.top]

    z = np.load(os.path.join(a.chains, "chains.npz"))
    th = np.asarray(z["theta"][:, a.burn // a.save_every:, :], dtype=float)     # (C, n, r)
    C = th.shape[0]
    u = th.reshape(-1, S.r) @ Vp
    g1, g2 = moments(u)
    halves = [moments(th[sl].reshape(-1, S.r) @ Vp) for sl in (slice(0, C // 2), slice(C // 2, C))]

    def block(idx):
        return dict(
            max_abs_skew=float(np.abs(g1[idx]).max()), max_abs_exkurt=float(np.abs(g2[idx]).max()),
            mean_abs_skew=float(np.abs(g1[idx]).mean()), mean_abs_exkurt=float(np.abs(g2[idx]).mean()),
            split_half_max_abs_diff_skew=float(np.abs(halves[0][0][idx] - halves[1][0][idx]).max()),
            split_half_max_abs_diff_exkurt=float(np.abs(halves[0][1][idx] - halves[1][1][idx]).max()))

    out = dict(chains_dir=os.path.abspath(a.chains), primal_dim=a.primal_dim, p=int(ms.p), r_plus=int(ms.r_plus),
               n_chains=int(C), n_samples_per_chain=int(th.shape[1]), burn=a.burn, top=a.top,
               top_directions=[dict(index=int(i), d=float(d[i]), tau=float(tau[i]),
                                    skew=float(g1[i]), exkurt=float(g2[i])) for i in top],
               top_summary=block(top), all_summary=block(np.arange(len(d))))
    with open(os.path.join(a.out, "gaussianity.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: out[k] for k in ("top_summary", "all_summary")}, indent=2))
    for t in out["top_directions"]:
        print(f"  u_{t['index']:<3d} d={t['d']:.3f} tau={t['tau']:+.2f}  skew={t['skew']:+.3f}  exkurt={t['exkurt']:+.3f}")


if __name__ == "__main__":
    main()
