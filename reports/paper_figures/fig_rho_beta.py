"""(beta, rho) posteriors of the naive block-pCN and the curve sampler (paper Figure 14, fig:rho-beta-joint).

  fig_e1_plane.pdf        naive block-pCN: post-adaptation (beta, rho) samples, one colour per chain, circles at
                          each chain's last state, truth star; no title
  fig_rho_beta_joint.pdf  (a) naive scatter + KDE 50%/90% regions, (b) curve sampler + level split, (c) both
                          contour sets; curve beta_bar(rho) with its 90% scatter, truth; shared legend below.
                          No panel titles (corr and sd of log beta are printed for the caption); (a)-(c) tags.

Data: paper_figures/data/e1_plane.npz, rho_beta_joint.npz -- written on the cluster by extract_cluster.py.

    python reports/paper_figures/fig_rho_beta.py         -> paper_figures/fig_{e1_plane,rho_beta_joint}.pdf
"""
import argparse
import os

import numpy as np
from scipy.stats import gaussian_kde

import paper_style as S
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HOW = "run reports/paper_figures/extract_cluster.py on the cluster and commit paper_figures/data/"


def plane(data, out):
    z = np.load(S.need(os.path.join(data, "e1_plane.npz"), HOW))
    B, R = z["beta"], z["rho"]
    cols = plt.cm.viridis(np.linspace(0, 0.95, B.shape[0]))
    fig, ax = plt.subplots(figsize=(S.HALF, 2.8))
    for c in range(B.shape[0]):
        ax.plot(B[c], R[c], ".", ms=1.2, color=cols[c], alpha=0.6, rasterized=True)
    for c in range(B.shape[0]):
        ax.plot(z["beta_last"][c], z["rho_last"][c], "o", ms=3.5, mfc=cols[c], mec="k", mew=0.5)
    ax.plot(float(z["beta_true"]), float(z["rho_true"]), "*", ms=11, mfc="yellow", mec="k", mew=0.6, ls="none",
            label="truth", zorder=5)
    ax.plot([], [], "o", ms=3.5, mfc="0.7", mec="k", mew=0.5, ls="none", label="last state")
    ax.set_xscale("log")
    S.plain_log_ticks(ax, "x")
    ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$\rho$")
    S.grid(ax)
    S.boxed_legend(ax, loc="upper right")
    fig.tight_layout(pad=0.3)
    S.save(fig, "fig_e1_plane", out)


def kde_levels(kde, pts, masses=(0.5, 0.9)):
    dens = np.sort(kde(pts))[::-1]
    cum = np.arange(1, len(dens) + 1) / len(dens)
    return [float(dens[np.searchsorted(cum, q)]) for q in sorted(masses, reverse=True)]


def joint(data, out):
    z = np.load(S.need(os.path.join(data, "rho_beta_joint.npz"), HOW))
    tr, tb = float(z["rho_true"]), float(z["beta_true"])
    runs = [("naive block-pCN", S.C_NAIVE, "e1"), ("curve sampler + level split", S.C_CURVE, "e4")]
    allr = np.concatenate([z[f"{k}_sc_rho"] for *_, k in runs]); alll = np.concatenate([z[f"{k}_sc_lb"] for *_, k in runs])
    rlo, rhi = np.percentile(allr, [0.2, 99.8]); llo, lhi = np.percentile(alll, [0.2, 99.8])
    pr, pl = 0.08 * (rhi - rlo), 0.08 * (lhi - llo)
    rlo, rhi = min(rlo - pr, tr - pr), max(rhi + pr, tr + pr)
    llo, lhi = min(llo - pl, np.log(tb) - pl), max(lhi + pl, np.log(tb) + pl)
    gx, gy = np.meshgrid(np.linspace(rlo, rhi, 160), np.linspace(llo, lhi, 160))
    grid = np.vstack([gx.ravel(), gy.ravel()])
    cg, cm, cs = z["band_rho"], z["band_m"], z["band_s"]
    ins = (cg >= rlo) & (cg <= rhi)

    fig, axs = plt.subplots(1, 3, figsize=(S.FULL, 2.75), sharex=True, sharey=True)
    for i, (lab, col, k) in enumerate(runs):
        pts = np.vstack([z[f"{k}_kde_rho"], z[f"{k}_kde_lb"]])
        kde = gaussian_kde(pts)
        lev = kde_levels(kde, pts)
        dens = kde(grid).reshape(gx.shape)
        axs[i].scatter(z[f"{k}_sc_rho"], np.exp(z[f"{k}_sc_lb"]), s=1.5, alpha=0.25, color=col, lw=0,
                       rasterized=True)
        for ax in (axs[i], axs[2]):
            ax.contour(gx, np.exp(gy), dens, levels=lev, colors=[col], linewidths=[1.6, 1.1],
                       linestyles=["-", "--"])
        print(f"caption: {lab}: corr(log rho, log beta) = {float(z[f'{k}_corr']):+.2f}, "
              f"sd(log beta) = {float(z[f'{k}_sd_lb']):.3f}")
    for ax, tag in zip(axs, "abc"):
        ax.plot(cg[ins], np.exp(cm[ins]), color="k", lw=1.0)
        ax.fill_between(cg[ins], np.exp(cm - 1.645 * cs)[ins], np.exp(cm + 1.645 * cs)[ins], color=S.C_GREY,
                        alpha=0.25, lw=0)
        ax.plot(tr, tb, marker="*", ms=10, mfc="white", mec="k", mew=1.0, zorder=5, ls="none")
        ax.set_yscale("log"); ax.set_xlim(rlo, rhi); ax.set_ylim(np.exp(llo), np.exp(lhi))
        ax.set_xlabel(r"$\rho$")
        ax.text(0.03, 0.97, f"({tag})", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(fc="w", ec="none", pad=0.5))
    t = [v for v in (0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10) if np.exp(llo) <= v <= np.exp(lhi)]
    axs[0].set_yticks(t); axs[0].set_yticklabels([f"{v:g}" for v in t]); axs[0].minorticks_off()
    axs[0].set_ylabel(r"$\beta$")
    axs[0].xaxis.set_major_locator(plt.MaxNLocator(4))
    handles = [Line2D([], [], color=S.C_NAIVE, lw=1.6, label="naive block-pCN"),
               Line2D([], [], color=S.C_CURVE, lw=1.6, label="curve sampler + level split"),
               Line2D([], [], color="0.3", lw=1.6, label="90% region"),
               Line2D([], [], color="0.3", lw=1.1, ls="--", label="50% region"),
               Line2D([], [], color="k", lw=1.0, label=r"curve $\bar\beta(\rho)$"),
               plt.Rectangle((0, 0), 1, 1, fc=S.C_GREY, alpha=0.25, label="curve 90% scatter"),
               Line2D([], [], marker="*", ms=8, mfc="white", mec="k", ls="none", label="truth")]
    fig.tight_layout(pad=0.3, rect=(0, 0.13, 1, 1), w_pad=0.6)
    S.boxed_legend(fig, handles=handles, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    S.save(fig, "fig_rho_beta_joint", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=S.DATA)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    plane(a.data, a.out)
    joint(a.data, a.out)


if __name__ == "__main__":
    main()
