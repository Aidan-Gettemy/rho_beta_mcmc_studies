"""
Monte Carlo comparison of the MSM prior and the global KLE prior (no data, no PDE solves).

Setup (brho.msm_local.MSMSetup): 32 x 32 unit square, squared-exponential kernel, ell = 0.1,
global KLE truncated at the energy that keeps r = 64 modes, primal 4 x 4 decomposition with
4 local modes per subdomain (p = 64), projection onto the global KLE (theta = B c).

Samples:   global  Y = T theta,      theta ~ N(0, I_r)
           MSM     Y = T B c,        c     ~ N(0, I_p)
Figure (3 x 3, filled contours, jet; global and MSM share one colorbar per row):
    row 1  pointwise variance   global | MSM | MSM - global
    row 2  pointwise mean       global | MSM | MSM - global
    row 3  sample covariance    global | MSM | MSM - global   (N x N, cell index m = ix * n + iy)
The sample moments are checked against the exact ones, diag(T T^T) and T Sigma_ms T^T.

    python experiments/msm_prior_moments.py [--n-samples 10000] [--seed 2026] [--out DIR]
"""
import _common  # noqa: F401  (threads, sys.path)
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from brho.msm_local import MSMSetup  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

CMAP, CMAP_DIFF, LEVELS = "jet", "RdBu_r", 30


def contour(ax, f, n, cmap, vmin, vmax, levels=LEVELS):
    """Filled contours of a cell field f (n*n,), index m = ix * n + iy, on the unit square.
    Values sit at cell centres; the edge rows and columns are repeated at 0 and 1 so the
    contours fill the square."""
    Z = np.asarray(f).reshape(n, n).T                      # Z[iy, ix]
    Z = Z[np.r_[0, 0:n, n - 1]][:, np.r_[0, 0:n, n - 1]]
    x = np.r_[0.0, (np.arange(n) + 0.5) / n, 1.0]
    lv = np.linspace(vmin, vmax, levels + 1)
    cs = ax.contourf(x, x, np.clip(Z, vmin, vmax), levels=lv, cmap=cmap)
    cs.set_rasterized(True)                                # small vector PDF
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    return cs


def colorbar(fig, cs, ax):
    cb = fig.colorbar(cs, ax=ax, fraction=0.046, pad=0.02)
    cb.locator = MaxNLocator(nbins=7); cb.update_ticks()
    return cb


def matrix_contour(ax, M, vmin, vmax, cmap, levels=LEVELS):
    """Filled contours of an N x N matrix, row index down the page."""
    N = M.shape[0]
    idx = np.arange(1, N + 1)
    lv = np.linspace(vmin, vmax, levels + 1)
    cs = ax.contourf(idx, idx, np.clip(M, vmin, vmax), levels=lv, cmap=cmap)
    cs.set_rasterized(True)                                # small vector PDF
    ax.set_xlim(1, N); ax.set_ylim(N, 1); ax.set_aspect("equal")
    return cs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-samples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=os.path.join(_common.REPO, "reports", "msm_prior_moments"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    S = MSMSetup(n=32, ell=0.1, blocks=4, primal_local_dim=4)       # r = 64, p = 64
    n, T, ms = S.n, S.kle.T, S.primal
    rng = np.random.default_rng(args.seed)

    Yg = rng.standard_normal((args.n_samples, S.r)) @ T.T                     # global prior samples
    Ym = (rng.standard_normal((args.n_samples, ms.p)) @ ms.B.T) @ T.T         # MSM prior samples

    mean_g, mean_m = Yg.mean(0), Ym.mean(0)
    cov_g, cov_m = np.cov(Yg, rowvar=False), np.cov(Ym, rowvar=False)
    var_g, var_m = np.diag(cov_g), np.diag(cov_m)

    # exact moments, as a check on the sampling
    cov_g_exact = T @ T.T
    cov_m_exact = T @ ms.Sigma @ T.T
    summary = dict(
        n_samples=args.n_samples, seed=args.seed, n=n, ell=S.ell, r=S.r, p=ms.p,
        kle_energy=float(S.kle.energy), rank_B=int(ms.r_plus),
        mean_var_global=float(var_g.mean()), mean_var_msm=float(var_m.mean()),
        mean_var_ratio=float(var_m.mean() / var_g.mean()),
        min_var_msm=float(var_m.min()), max_var_msm=float(var_m.max()),
        exact_mean_var_ratio=float(np.diag(cov_m_exact).mean() / np.diag(cov_g_exact).mean()),
        max_abs_cov_error_global=float(np.abs(cov_g - cov_g_exact).max()),
        max_abs_cov_error_msm=float(np.abs(cov_m - cov_m_exact).max()),
        max_abs_mean_global=float(np.abs(mean_g).max()), max_abs_mean_msm=float(np.abs(mean_m).max()),
        Sigma_11=float(ms.Sigma[0, 0]),
    )

    fig, ax = plt.subplots(3, 3, figsize=(15, 14.2), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.02, hspace=0.02)
    fig.suptitle(f"Prior moments, {args.n_samples:,} samples: global KLE (r = {S.r}) vs "
                 f"MSM {S.blocks}$\\times${S.blocks}, {ms.r_k[0]} local modes, projected", fontsize=13)

    def field_row(i, name, fg, fm, lo, hi, dlim):
        a, b, c = ax[i]
        cs = contour(a, fg, n, CMAP, lo, hi, LEVELS)
        contour(b, fm, n, CMAP, lo, hi, LEVELS)
        colorbar(fig, cs, [a, b])
        cd = contour(c, fm - fg, n, CMAP_DIFF, -dlim, dlim, LEVELS)
        colorbar(fig, cd, c)
        a.set_title(f"Global pointwise {name}"); b.set_title(f"MSM pointwise {name}")
        c.set_title("MSM $-$ global")
        for g in (0.25, 0.5, 0.75):                          # subdomain interfaces
            for axx in (b, c):
                axx.axvline(g, color="k", lw=0.6, ls="--"); axx.axhline(g, color="k", lw=0.6, ls="--")

    vhi = max(1.5, float(np.ceil(10 * max(var_g.max(), var_m.max())) / 10))
    dvar = float(np.ceil(10 * np.abs(var_m - var_g).max()) / 10)
    field_row(0, "variance", var_g, var_m, 0.0, vhi, dvar)
    field_row(1, "mean", mean_g, mean_m, -1.0, 1.0, 0.5)

    a, b, c = ax[2]
    clo = float(np.floor(10 * min(cov_g.min(), cov_m.min())) / 10)
    chi = float(np.ceil(10 * max(cov_g.max(), cov_m.max())) / 10)
    cs = matrix_contour(a, cov_g, clo, chi, CMAP)
    matrix_contour(b, cov_m, clo, chi, CMAP)
    colorbar(fig, cs, [a, b])
    dmax = float(np.abs(cov_m - cov_g).max())
    cd = matrix_contour(c, cov_m - cov_g, -dmax, dmax, CMAP_DIFF)
    colorbar(fig, cd, c)
    a.set_title("Global prior covariance"); b.set_title("MSM prior covariance")
    c.set_title("MSM $-$ global")
    for axx in (a, b, c):
        axx.set_xlabel("cell index"); axx.set_ylabel("cell index")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"msm_prior_moments.{ext}"), dpi=200)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
