"""Figure 1 of the beta-rho paper: the fixed-(beta, rho) grid study as one figure at the printed width.

(a) Posterior-mean misfit RMS/sigma_p of each fixed-(beta, rho) pCN chain, drawn as a 5x5 table.
(b) Posterior-mean log kappa of the same 25 chains, on one shared colour scale (jet, smooth interpolation).
Rows run over rho (largest at the top) and columns over beta in both panels, so row k of (a) is row k of (b).
The true (beta, rho) cell is outlined in both panels.

The figure is drawn at 7.0 in wide (the paper's text width is 7.5 in) and should be included with no scaling
(\\includegraphics{fig_grid_paper.pdf}) so the 8-9 pt text prints at that size.

    python fig_grid_paper.py                                        # default run, writes fig_grid_paper.{pdf,png}
    python fig_grid_paper.py --results runs/e2_grid_2026-09/results/e2_grid --out path/fig_grid_paper

Reads grid.npz (betas, rhos, beta, rho, rms, mean_G) and truth.npz (sigma_p, logK_true, beta_true, rho_true).
log kappa = log(beta) + rho * G, as in report_grid.py.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_RESULTS = os.path.join(REPO, "runs", "e2_grid_2026-09", "results", "e2_grid")
DEFAULT_OUT = os.path.join(REPO, "runs", "e2_grid_2026-09", "figures", "e2_grid", "fig_grid_paper")

WIDTH, HEIGHT = 7.0, 3.25          # inches, the size it prints at
TRUTH_COLOR = "C3"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})


def cell(betas, rhos, b, r):
    """(row, col) of pair (b, r): rows run over rho from largest (top) to smallest, columns over beta."""
    return len(rhos) - 1 - int(np.argmin(abs(rhos - r))), int(np.argmin(abs(betas - b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=DEFAULT_RESULTS, help="folder holding grid.npz and truth.npz")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output path without extension (.pdf and .png are written)")
    a = ap.parse_args()

    z = np.load(os.path.join(a.results, "grid.npz"))
    t = np.load(os.path.join(a.results, "truth.npz"))
    betas, rhos = np.asarray(z["betas"]), np.asarray(z["rhos"])
    beta, rho, rms = z["beta"], z["rho"], z["rms"]
    sig = float(t["sigma_p"])
    nb, nr = len(betas), len(rhos)
    n = int(round(np.sqrt(z["mean_G"].shape[1])))
    lks = [np.log(b) + r * g for b, r, g in zip(beta, rho, z["mean_G"])]
    v0, v1 = np.percentile(np.concatenate(lks + [t["logK_true"]]), [1, 99])
    ti, tj = cell(betas, rhos, float(t["beta_true"]), float(t["rho_true"]))

    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    gs = GridSpec(1, 2, width_ratios=[1, 1.18], wspace=0.12, left=0.065, right=0.895, bottom=0.13, top=0.90,
                  figure=fig)

    # (a) misfit table
    ax = fig.add_subplot(gs[0])
    M = np.full((nr, nb), np.nan)
    for b_, r_, m_ in zip(beta, rho, rms):
        M[cell(betas, rhos, b_, r_)] = m_ / sig
    ax.imshow(M, cmap="Greys", vmin=0.9, vmax=1.8, aspect="equal")
    for i in range(nr):
        for j in range(nb):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5)
    ax.add_patch(plt.Rectangle((tj - .5, ti - .5), 1, 1, fill=False, ec=TRUTH_COLOR, lw=1.4))
    ax.set_xticks(range(nb), [f"{b:g}" for b in betas])
    ax.set_yticks(range(nr), [f"{r:g}" for r in rhos[::-1]])
    ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$\rho$")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(r"(a) misfit $\mathrm{RMS}/\sigma_p$")

    # (b) posterior-mean log kappa mosaic, labels on the outer edges only
    sub = gs[1].subgridspec(nr, nb, wspace=0.04, hspace=0.04)
    im = None
    for k, (b_, r_) in enumerate(zip(beta, rho)):
        i, j = cell(betas, rhos, b_, r_)
        ax = fig.add_subplot(sub[i, j])
        im = ax.imshow(lks[k].reshape(n, n).T, origin="lower", cmap="jet", vmin=v0, vmax=v1,
                       interpolation="bicubic")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
        if i == nr - 1:
            ax.set_xlabel(f"{b_:g}", fontsize=8, labelpad=2)
        if j == 0:
            ax.set_ylabel(f"{r_:g}", fontsize=8, rotation=0, ha="right", va="center", labelpad=3)
        if i == 0 and j == nb // 2:
            ax.set_title(r"(b) posterior-mean $\log\kappa$")
        if (i, j) == (ti, tj):
            for s in ax.spines.values():
                s.set_edgecolor(TRUTH_COLOR); s.set_linewidth(1.4)
    fig.text(0.72, 0.035, r"$\beta$", fontsize=9, ha="center")
    cax = fig.add_axes([0.91, 0.13, 0.013, 0.77])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.4)
    cb.set_label(r"$\log\kappa$")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out + ".pdf")
    fig.savefig(a.out + ".png", dpi=300)
    print("wrote", a.out + ".pdf", "and .png")


if __name__ == "__main__":
    main()
