"""
Precision correction of the MSM (primal, projected) posterior towards the global-prior posterior.

The MSM chain samples  pi_m(theta) ~ exp(-Phi(theta)) N(theta; 0, Sigma_p),  Sigma_p = B B^T,
which lives on U = range(B) (58 of the r = 64 global directions for the 4 x 4 primal grid with
4 local modes).  Split theta = V_+ u + V_0 w (u in U, w in its orthogonal complement).  If the
posterior is Gaussian in theta, the data enter as a precision H and a linear term b, the same
under both priors:
    MSM:     Cov(u)^-1 = diag(1/d_+) + H_UU,      b_U = Cov(u)^-1 E[u]
    global:  Cov_g(u)  = (I + H_UU)^-1,           E_g[u] = Cov_g(u) b_U
ASSUMPTION (only when B is rank deficient, e.g. 4 local modes: 6 null directions): the data do
not inform w (H_UW = 0, H_WW = 0), so the global posterior keeps the prior N(0, I) on w.  With
6 local modes B has full rank (r_+ = 64), w is empty and no assumption is made.  Checked at the end with a Gauss-Newton Hessian of Phi (64 extra forward
solves per point, a few posterior points).

Steps
  1. prior-only check (Phi = 0, direct draws from N(0, Sigma_p)): the correction must return N(0, I) on U;
  2. correct the chains in --chains DIR (run_msm_chains.py --kind primal_raw) after --burn iterations;
  3. compare the corrected log-kappa mean and sd with the global pCN reference (--ref fields.npz);
     split-half (first / second half of the chains) gives the Monte Carlo spread of the correction;
  4. Gauss-Newton H in the (u, w) coordinates at --gn-points posterior samples: is H_WW small against 1?

    python experiments/msm_precision_correction.py --chains DIR --primal-dim 4 --save-every 100 \
        --ref runs/msm_local_kle_2026-11/exp1_global/post/fields.npz --out reports/msm_precision_correction/d4
"""
import _common  # noqa: F401
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from brho.msm_local import MSMSetup  # noqa: E402
from brho import msm_sampler as MS  # noqa: E402


def contour(ax, f, n, cmap, vmin, vmax, levels=30):
    """Filled contours of a cell field f (n*n,), index m = ix * n + iy, filled to the edges of the unit square."""
    Z = np.asarray(f).reshape(n, n).T
    Z = Z[np.r_[0, 0:n, n - 1]][:, np.r_[0, 0:n, n - 1]]
    x = np.r_[0.0, (np.arange(n) + 0.5) / n, 1.0]
    cs = ax.contourf(x, x, np.clip(Z, vmin, vmax), levels=np.linspace(vmin, vmax, levels + 1), cmap=cmap)
    cs.set_rasterized(True)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    return cs


TITLE_SIZE = 30     # panel titles; the figure is printed at a third to a half of the text width


def draw_figure(mean_g, sd_g, mean_ms, sd_ms, mean_c, sd_c, n, local_modes, path, title_size=TITLE_SIZE):
    """3 x 3 panels: means, sds, and sd ratios / mean difference. Writes path.png and path.pdf."""
    fig, ax = plt.subplots(3, 3, figsize=(15, 14.6), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.04, wspace=0.03, hspace=0.03)
    def title(axx, t):
        axx.set_title(t, fontsize=title_size, linespacing=1.0)
    def cbar(cs, axs):
        cb = fig.colorbar(cs, ax=axs, fraction=0.046, pad=0.02)
        cb.locator = MaxNLocator(nbins=7); cb.update_ticks()
    lo = float(np.floor(10 * min(mean_g.min(), mean_ms.min(), mean_c.min())) / 10)
    hi = float(np.ceil(10 * max(mean_g.max(), mean_ms.max(), mean_c.max())) / 10)
    tag = f"\n({int(local_modes)} local modes)"
    for j, (f, t) in enumerate([(mean_g, "Global pCN\nposterior mean"), (mean_ms, "MSM posterior mean" + tag),
                                (mean_c, "Corrected\nMSM mean")]):
        cs = contour(ax[0, j], f, n, "jet", lo, hi)
        title(ax[0, j], t)
    cbar(cs, list(ax[0]))
    shi = float(np.ceil(10 * max(sd_g.max(), sd_ms.max(), sd_c.max())) / 10)
    for j, (f, t) in enumerate([(sd_g, "Global pCN\nposterior sd"), (sd_ms, "MSM posterior sd" + tag),
                                (sd_c, "Corrected\nMSM sd")]):
        cs = contour(ax[1, j], f, n, "jet", 0.0, shi)
        title(ax[1, j], t)
    cbar(cs, list(ax[1]))
    rr = max(np.abs(sd_ms / sd_g - 1).max(), np.abs(sd_c / sd_g - 1).max())
    cs = contour(ax[2, 0], sd_ms / sd_g, n, "RdBu_r", 1 - rr, 1 + rr); title(ax[2, 0], "MSM sd /\nglobal sd")
    contour(ax[2, 1], sd_c / sd_g, n, "RdBu_r", 1 - rr, 1 + rr); title(ax[2, 1], "Corrected sd /\nglobal sd")
    cbar(cs, [ax[2, 0], ax[2, 1]])
    dm = float(np.abs(mean_c - mean_g).max())
    cs = contour(ax[2, 2], mean_c - mean_g, n, "RdBu_r", -dm, dm); title(ax[2, 2], "Corrected mean $-$\nglobal mean")
    cbar(cs, ax[2, 2])
    for axx in ax.ravel():
        for g in (0.25, 0.5, 0.75):
            axx.axvline(g, color="k", lw=0.5, ls="--"); axx.axhline(g, color="k", lw=0.5, ls="--")
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)



def correct(u, d_plus):
    """Precision correction on U from samples u (n, k).  Returns corrected mean, covariance on U and H."""
    m = u.mean(0)
    S = np.cov(u, rowvar=False)
    P = np.linalg.inv(S)
    H = P - np.diag(1.0 / d_plus)
    b = P @ m
    A = np.eye(len(m)) + H
    ev = np.linalg.eigvalsh(A)
    if ev.min() <= 0:
        raise SystemExit(f"I + H is not positive definite (min eigenvalue {ev.min():.3g}): too few samples")
    Sg = np.linalg.inv(A)
    return Sg @ b, Sg, H, m, S


def field_moments(T, Vp, V0, mu_u, S_u, w_prior=True):
    mu = Vp @ mu_u
    Sig = Vp @ S_u @ Vp.T + (V0 @ V0.T if w_prior else 0.0)
    return T @ mu, np.sqrt(np.einsum("ij,jk,ik->i", T, Sig, T))


def interface_mask(n, blocks=4, width=1):
    """Cells within `width` cells of an interior subdomain interface."""
    ix = np.arange(n)
    edge = np.zeros(n, bool)
    for k in range(1, blocks):
        c = k * n // blocks
        edge[max(c - width, 0):c + width] = True
    E = edge[:, None] | edge[None, :]                    # index m = ix * n + iy
    return E.ravel()


def gaussian_draws(mu, Sig, n, rng):
    """n draws from N(mu, Sig), Sig positive semi-definite (rank-deficient allowed)."""
    w, V = np.linalg.eigh((Sig + Sig.T) / 2)
    L = V * np.sqrt(np.clip(w, 0, None))
    return mu[None] + rng.standard_normal((n, len(mu))) @ L.T


def pressure_samples(a, S, data, T, Vp, V0, mu_u, S_u, flat, mean_c, sd_c, mean_ms, sd_ms, mean_g, rng):
    """Push theta draws through the forward model. Three sets of the same size:
    corrected Gaussian N(mu, Gamma); Gaussian fitted to the MSM chains (check of the Gaussian route);
    actual MSM chain states (what the chain itself gives). Relative error as in the chains: ||p_obs - d|| / ||d||."""
    nP = a.n_pressure
    mu = Vp @ mu_u
    Gam = Vp @ S_u @ Vp.T + V0 @ V0.T
    sets = {"corrected_gaussian": gaussian_draws(mu, Gam, nP, rng),
            "msm_gaussian": gaussian_draws(flat.mean(0), np.cov(flat, rowvar=False), nP, rng),
            "msm_chain_states": flat[rng.choice(len(flat), nP, replace=False)]}
    lk_true = S.kle.field(data.theta_true)
    p_true = S.phys.solve(np.exp(lk_true))
    res, save = {}, dict(logk_true=lk_true, p_true=p_true, logk_mean_corrected=mean_c, logk_sd_corrected=sd_c,
                         logk_mean_msm=mean_ms, logk_sd_msm=sd_ms, logk_mean_global=mean_g, grid_n=S.n)
    for name, th in sets.items():
        P = np.array([S.phys.solve(np.exp(S.kle.field(t))) for t in th])
        rel = np.linalg.norm(P[:, S.phys.obs_mask] - data.d[None], axis=1) / data.dnorm
        res[name] = dict(n=nP, relerr_median=float(np.median(rel)), relerr_mean=float(rel.mean()),
                         p_sd_mean=float(P.std(0).mean()))
        save[f"p_mean_{name}"], save[f"p_sd_{name}"], save[f"relerr_{name}"] = P.mean(0), P.std(0), rel
    rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
    res["logk_err_rms_vs_truth"] = dict(corrected=rms(mean_c - lk_true), msm=rms(mean_ms - lk_true),
                                         global_=rms(mean_g - lk_true))
    res["noise_relerr"] = float(data.relerr_truth)
    np.savez_compressed(os.path.join(a.out, "fields_corrected.npz"), **save)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chains", required=True)
    ap.add_argument("--title-size", type=float, default=TITLE_SIZE, help="font size of the panel titles")
    ap.add_argument("--ref", required=True, help="fields.npz of the global pCN run (run_logk_mean, run_logk_sd)")
    ap.add_argument("--primal-dim", type=int, default=4,
                    help="local modes per primal block of the chains (4 or 6); 0 = 95%% local energy (the dd_end runs: 6 modes)")
    ap.add_argument("--sigma-rel", type=float, default=0.003, help="likelihood level of the chains (run summary: sigma_rel)")
    ap.add_argument("--data-relerr", type=float, default=None, help="data noise of the chains (run summary: data_relerr)")
    ap.add_argument("--data-seed", type=int, default=2026, help="data / truth seed of the chains (run summary: data_seed)")
    ap.add_argument("--burn", type=int, default=50000)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--gn-points", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n-pressure", type=int, default=0,
                    help="if > 0: draw this many theta from the corrected Gaussian N(mu, Gamma), solve for the pressure, "
                         "and write fields_corrected.npz (corrected log-kappa and pressure fields, relative errors). "
                         "As a check, the same number of draws from the Gaussian fitted to the uncorrected MSM chains and "
                         "the same number of actual MSM chain states are solved too.")
    ap.add_argument("--out", default=os.path.join(_common.REPO, "reports", "msm_precision_correction"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    S = MSMSetup(primal_local_dim=(a.primal_dim or None))
    ms, T, n = S.primal, S.kle.T, S.n
    Vp, V0, d_plus = ms.Vp, ms.V0, ms.d[:ms.r_plus]
    out = dict(r=S.r, primal_dim=a.primal_dim, p=int(ms.p), r_plus=int(ms.r_plus), null_dim=int(S.r - ms.r_plus),
               burn=a.burn, save_every=a.save_every, chains_dir=os.path.abspath(a.chains),
               sigma_rel=a.sigma_rel, data_relerr=a.data_relerr, data_seed=a.data_seed)

    # ---- 1. prior-only check
    c = rng.standard_normal((20000, ms.p))
    u0 = (c @ ms.B.T) @ Vp
    mu0, S0, H0, _, _ = correct(u0, d_plus)
    out["prior_check"] = dict(n=20000, max_abs_Sg_minus_I=float(np.abs(S0 - np.eye(len(d_plus))).max()),
                              max_abs_mean=float(np.abs(mu0).max()),
                              max_abs_H=float(np.abs(H0).max()))

    # ---- 2. correct the chains
    z = np.load(os.path.join(a.chains, "chains.npz"))
    th = z["theta"]                        # (C, n_save, r)
    C = th.shape[0]
    j0 = a.burn // a.save_every
    th = np.asarray(th[:, j0:, :], dtype=float)
    out["n_chains"], out["n_samples_per_chain"] = int(C), int(th.shape[1])
    u = th.reshape(-1, S.r) @ Vp
    off = np.abs(th.reshape(-1, S.r) @ V0).max() if V0.shape[1] else 0.0
    out["max_abs_w_in_chain"] = float(off)               # must be ~0: the primal chain lives on U

    mu_g, Sg, H, m_ms, S_ms = correct(u, d_plus)
    mean_c, sd_c = field_moments(T, Vp, V0, mu_g, Sg)
    flat = th.reshape(-1, S.r)
    mean_ms = T @ flat.mean(0)                                   # same as the sample moments of T theta,
    sd_ms = np.sqrt(np.einsum("ij,jk,ik->i", T, np.cov(flat, rowvar=False, bias=True), T))   # without forming every field
    out["H_UU_eigs"] = dict(min=float(np.linalg.eigvalsh(H).min()), max=float(np.linalg.eigvalsh(H).max()))

    halves = []
    for sl in (slice(0, C // 2), slice(C // 2, C)):
        uh = th[sl].reshape(-1, S.r) @ Vp
        mh, Sh, _, _, _ = correct(uh, d_plus)
        halves.append(field_moments(T, Vp, V0, mh, Sh))

    # ---- 3. compare with the global reference
    R = np.load(a.ref)
    mean_g, sd_g = R["run_logk_mean"], R["run_logk_sd"]
    band = interface_mask(n)
    def stats(mean, sd):
        return dict(sd_ratio_mean=float((sd / sd_g).mean()),
                    sd_ratio_interface=float((sd / sd_g)[band].mean()),
                    sd_ratio_interior=float((sd / sd_g)[~band].mean()),
                    mean_rms_diff=float(np.sqrt(np.mean((mean - mean_g) ** 2))),
                    mean_rms_diff_over_sd=float(np.sqrt(np.mean(((mean - mean_g) / sd_g) ** 2))))
    out["msm_uncorrected"] = stats(mean_ms, sd_ms)
    out["corrected"] = stats(mean_c, sd_c)
    out["split_half_corrected"] = [stats(*h) for h in halves]
    out["split_half_sd_rms_diff"] = float(np.sqrt(np.mean((halves[0][1] - halves[1][1]) ** 2)))
    out["global_ref_logk_sd_mean"] = float(sd_g.mean())

    # ---- 4. Gauss-Newton check of the assumption on w
    data = MS.Data(S, a.sigma_rel, a.data_seed, data_relerr=a.data_relerr)
    V = np.hstack([Vp, V0])                              # columns: 58 u directions, 6 w directions
    eps = 1e-4
    pts = flat[rng.choice(len(flat), a.gn_points, replace=False)]
    Hs = []
    for t0 in pts:
        _, p0, _ = S.phys.forward(np.exp(S.kle.field(t0)))
        J = np.empty((p0.size, S.r))
        for k in range(S.r):
            _, pk, _ = S.phys.forward(np.exp(S.kle.field(t0 + eps * V[:, k])))
            J[:, k] = (pk - p0) / eps
        Hs.append(data.w * J.T @ J)                      # Gauss-Newton Hessian of Phi in (u, w) coordinates
    Hgn = np.mean(Hs, 0)
    k = ms.r_plus
    H_WW, H_UW, H_UU = Hgn[k:, k:], Hgn[:k, k:], Hgn[:k, :k]
    out["gauss_newton"] = dict(
        points=a.gn_points,
        H_WW_eigs=[float(x) for x in np.linalg.eigvalsh(H_WW)] if H_WW.size else [],
        H_UW_max_abs=float(np.abs(H_UW).max()) if H_UW.size else 0.0,
        H_UU_eigs_minmax=[float(np.linalg.eigvalsh(H_UU).min()), float(np.linalg.eigvalsh(H_UU).max())],
        H_UU_diag_median=float(np.median(np.diag(H_UU))),
        sampled_H_UU_diag_median=float(np.median(np.diag(H))),
    )
    # the linearized global posterior with the full GN H, for scale: how much does w change the field sd?
    Sg_full = np.linalg.inv(np.eye(S.r) + Hgn)
    Sg_noW = np.zeros_like(Sg_full)
    Sg_noW[:k, :k] = np.linalg.inv(np.eye(k) + H_UU); Sg_noW[k:, k:] = np.eye(S.r - k)
    sd_full = np.sqrt(np.einsum("ij,jk,ik->i", T @ V, Sg_full, T @ V))
    sd_noW = np.sqrt(np.einsum("ij,jk,ik->i", T @ V, Sg_noW, T @ V))
    out["gauss_newton"]["field_sd_ratio_assumption_vs_full"] = dict(
        mean=float((sd_noW / sd_full).mean()), max=float((sd_noW / sd_full).max()))

    # ---- figure (fields saved too, so the figure can be redrawn without the chains)
    np.savez_compressed(os.path.join(a.out, "fields_figure.npz"), mean_g=mean_g, sd_g=sd_g, mean_ms=mean_ms,
                        sd_ms=sd_ms, mean_c=mean_c, sd_c=sd_c, grid_n=n, local_modes=ms.r_k[0])
    draw_figure(mean_g, sd_g, mean_ms, sd_ms, mean_c, sd_c, n, ms.r_k[0],
                os.path.join(a.out, "msm_precision_correction"), a.title_size)

    # ---- 6. pressure from the corrected Gaussian (optional)
    if a.n_pressure > 0:
        out["pressure"] = pressure_samples(a, S, data, T, Vp, V0, mu_g, Sg, flat, mean_c, sd_c, mean_ms, sd_ms,
                                           mean_g, rng)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
