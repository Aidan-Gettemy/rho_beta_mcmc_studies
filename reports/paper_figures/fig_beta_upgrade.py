"""Effect of the level-split draw on the curve-sampler posterior (paper Figure 13, bottom; fig:beta_methods).

Left: log beta on the curve (red) and after the level split (blue, weighted), truth (black), 90% intervals pale.
Middle: (rho, beta) samples on the curve and after the split, inside the curve +-2 s(rho) band.
Right: rho without and with the importance weights. No panel titles: the beta intervals and the weight ESS
are printed for the caption.

Data: paper_figures/data/e4_beta_upgrade.npz -- written on the cluster by extract_cluster.py.

    python reports/paper_figures/fig_beta_upgrade.py     -> paper_figures/fig_beta_upgrade.pdf
"""
import argparse
import json
import os

import numpy as np

import paper_style as S
import matplotlib.pyplot as plt

HOW = "run reports/paper_figures/extract_cluster.py on the cluster and commit paper_figures/data/"
RED, BLUE = S.C_BETA, S.C_CURVE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=S.DATA)
    ap.add_argument("--n-scatter", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    z = np.load(S.need(os.path.join(a.data, "e4_beta_upgrade.npz"), HOW))
    rho, m, lb, w = z["rho"], z["lb_hard"], z["lb_up"], z["w"]
    rt, bt = float(z["rho_true"]), float(z["beta_true"])
    q = json.loads(str(z["summary"]))
    bh, bu = q["beta_hard"], q["beta_upgraded"]
    N = len(rho)

    fig, ax = plt.subplots(1, 3, figsize=(S.FULL, 2.3))
    bins = np.linspace(min(lb.min(), m.min()) - 0.1, max(lb.max(), m.max()) + 0.1, 60)
    for s_, col in ((bh, RED), (bu, BLUE)):
        ax[0].axvspan(np.log(s_["lo"]), np.log(s_["hi"]), color=col, alpha=0.08, lw=0)
    ax[0].hist(m, bins, density=True, alpha=0.65, color=RED, label="on the curve")
    ax[0].hist(lb, bins, weights=w * N, density=True, alpha=0.65, color=BLUE, label="after the split")
    ax[0].axvline(np.log(bt), color="k", lw=1.4, label="truth")
    ax[0].set_xlabel(r"$\log\beta$"); ax[0].set_ylabel("density")
    S.boxed_legend(ax[0], loc="upper right", fontsize=7.5)

    rng = np.random.default_rng(a.seed)
    sub = rng.choice(N, size=min(a.n_scatter, N), replace=False)
    xx, mm, ss = z["band_rho"], z["band_m"], z["band_s"]
    ax[1].fill_between(xx, np.exp(mm - 2 * ss), np.exp(mm + 2 * ss), color="0.88", lw=0, zorder=0,
                       label=r"curve $\pm 2s(\rho)$")
    ax[1].plot(xx, np.exp(mm), color="0.4", lw=0.9, zorder=1)
    ax[1].scatter(rho[sub], np.exp(lb[sub]), s=2, alpha=0.3, color=BLUE, lw=0, zorder=2, rasterized=True,
                  label="after the split")
    ax[1].scatter(rho[sub], np.exp(m[sub]), s=2, alpha=0.6, color=RED, lw=0, zorder=3, rasterized=True,
                  label="on the curve")
    ax[1].plot(rt, bt, "*", ms=10, mfc="yellow", mec="k", mew=0.6, zorder=4, ls="none", label="truth")
    ax[1].set_yscale("log"); ax[1].set_xlabel(r"$\rho$"); ax[1].set_ylabel(r"$\beta$")
    S.plain_log_ticks(ax[1], "y")
    from matplotlib.lines import Line2D
    hs = [plt.Rectangle((0, 0), 1, 1, fc="0.88"),
          Line2D([], [], marker="o", ms=3, color=BLUE, ls="none"),
          Line2D([], [], marker="o", ms=3, color=RED, ls="none"),
          Line2D([], [], marker="*", ms=7, mfc="yellow", mec="k", mew=0.6, ls="none")]
    S.boxed_legend(ax[1], hs, [r"curve $\pm 2s(\rho)$", "after the split", "on the curve", "truth"],
                   loc="upper left", fontsize=7)

    rb = np.linspace(rho.min(), rho.max(), 45)
    ax[2].hist(rho, rb, density=True, alpha=0.65, color=RED, label="unweighted")
    ax[2].hist(rho, rb, weights=w * N, density=True, alpha=0.65, color=BLUE, label="weighted")
    ax[2].axvline(rt, color="k", lw=1.4, label="truth")
    ax[2].set_xlabel(r"$\rho$"); ax[2].set_ylabel("density")
    S.boxed_legend(ax[2], loc="upper right", fontsize=7.5)
    for a_ in ax:
        S.grid(a_)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    S.save(fig, "fig_beta_upgrade", a.out)
    print(f"caption: beta on the curve {bh['median']:.2f} [{bh['lo']:.2f}, {bh['hi']:.2f}] -> after the split "
          f"{bu['median']:.2f} [{bu['lo']:.2f}, {bu['hi']:.2f}]; weight ESS {100 * float(z['ess_fraction']):.1f}%")


if __name__ == "__main__":
    main()
