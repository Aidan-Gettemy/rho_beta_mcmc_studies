"""Posterior of log kappa, naive block-pCN against the curve sampler (paper Figure 7, fig:field-naive-vs-curve).

Left: the one reference (true) log kappa field. Then one row per sampler (naive on top, curve sampler below):
posterior mean, posterior sd, and the slice at y = 0.52 with the pointwise 90% band, posterior mean and truth.
Fields are filled contours in jet; reference and the two means share one colour scale, the two sds another.
Field panels keep short titles (larger font); the slices have none and only the top one carries the legend.

Data: paper_figures/data/field_e1.npz, field_e4.npz -- written on the cluster by extract_cluster.py.

    python reports/paper_figures/fig_field.py            -> paper_figures/fig_field.pdf
"""
import argparse
import os

import numpy as np

import paper_style as S
import matplotlib.pyplot as plt

HOW = "run reports/paper_figures/extract_cluster.py on the cluster and commit paper_figures/data/"
NLEV = 24
TITLE = 10


def img(v, n):
    return np.asarray(v, float).reshape(n, n)       # [i_x, j_y], as brho.plotting.plane (2D)


def contour(ax, v, n, levels):
    x = np.concatenate([[0.0], (np.arange(n) + 0.5) / n, [1.0]])     # cell centres + the walls (edge values)
    cs = ax.contourf(x, x, np.pad(img(v, n), 1, mode="edge").T, levels=levels, cmap="jet", extend="both")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"]); ax.set_yticklabels(["0", "0.5", "1"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    return cs


def smap(levels):
    """Colour-bar mappable with a continuous linear scale (a contour set's own bar spaces ticks unevenly)."""
    import matplotlib as mpl
    from matplotlib.colors import BoundaryNorm
    return mpl.cm.ScalarMappable(norm=BoundaryNorm(levels, 256, extend="both"), cmap="jet")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=S.DATA)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    F = {k: np.load(S.need(os.path.join(a.data, f"field_{k}.npz"), HOW)) for k in ("e1", "e4")}
    n = int(F["e4"]["n"]); truth = F["e4"]["truth"]
    if not np.allclose(F["e1"]["truth"], truth):
        print("warning: the two runs have different truths; the reference shown is the curve sampler's")
    v0 = min(truth.min(), F["e1"]["mean"].min(), F["e4"]["mean"].min())
    v1 = max(truth.max(), F["e1"]["mean"].max(), F["e4"]["mean"].max())
    lev = np.linspace(v0, v1, NLEV + 1)
    sd1 = max(F["e1"]["sd"].max(), F["e4"]["sd"].max()); sd0 = min(F["e1"]["sd"].min(), F["e4"]["sd"].min())
    lsd = np.linspace(sd0, sd1, NLEV + 1)

    W, H = S.FULL, 3.45                                          # inches; axes placed explicitly below
    fig = plt.figure(figsize=(W, H))

    def axes(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    side, rows = 1.2, (1.99, 0.42)                              # field size, y0 of the two rows
    ax_ref = axes(0.4, 1.205, side, side)
    cs = contour(ax_ref, truth, n, lev)
    ax_ref.set_title(r"reference $\log\kappa$", fontsize=TITLE)
    ax_ref.set_xlabel("$x$", labelpad=1); ax_ref.set_ylabel("$y$", labelpad=1)
    cb = fig.colorbar(smap(lev), cax=axes(0.4, 0.62, side, 0.07), orientation="horizontal")
    cb.set_label(r"$\log\kappa$ (reference, means)", fontsize=8.5)
    cb.outline.set_linewidth(0.4)
    cb.ax.xaxis.set_major_locator(plt.MaxNLocator(4)); cb.minorticks_off()

    jr = int(F["e4"]["jr"]); xs = F["e4"]["xc"]
    line = lambda v: img(v, n)[:, jr]                           # noqa: E731
    sd_cs, slices = None, []
    for r, (k, name) in enumerate((("e1", "naive"), ("e4", "curve sampler"))):
        z, y0 = F[k], rows[r]
        ax = axes(1.92, y0, side, side); contour(ax, z["mean"], n, lev)
        ax.set_title(f"mean, {name}", fontsize=TITLE)
        ax.axhline(xs[jr], color="w", lw=0.8, ls="--")
        ax2 = axes(3.27, y0, side, side); sd_cs = contour(ax2, z["sd"], n, lsd)
        ax2.set_title(f"sd, {name}", fontsize=TITLE)
        ax2.set_yticklabels([])
        if r == 0:
            ax.set_xticklabels([]); ax2.set_xticklabels([])
        ax3 = axes(5.62, y0, 1.3, side)
        ax3.fill_between(xs, line(z["lo"]), line(z["hi"]), color=S.C_BAND, alpha=0.5, lw=0, label="90% band")
        ax3.plot(xs, line(z["mean"]), color=S.C_SLICE_MEAN, lw=1.3, label="posterior mean")
        ax3.plot(xs, line(truth), "k-", lw=1.6, label="truth")
        ax3.set_xlim(0, 1); ax3.set_xticks([0, 0.5, 1]); ax3.set_xticklabels(["0", "0.5", "1"])
        ax3.set_ylabel(r"$\log\kappa$", labelpad=1)
        S.grid(ax3)
        slices.append(ax3)
        if r == 0:
            ax3.set_xticklabels([])
            S.boxed_legend(ax3, loc="upper right", fontsize=7)
        else:
            ax3.set_xlabel(f"$x$ (slice $y = {xs[jr]:.2f}$)", labelpad=1)
        print(f"caption: {name}: pointwise 90% coverage {float(z['coverage']):.0%}")
    ylo = min(ax.get_ylim()[0] for ax in slices); yhi = max(ax.get_ylim()[1] for ax in slices)
    for ax in slices:                                           # same y range in both slices
        ax.set_ylim(ylo, yhi)
    cb2 = fig.colorbar(smap(lsd), cax=axes(4.6, rows[1], 0.08, rows[0] + side - rows[1]))
    cb2.set_label(r"posterior sd of $\log\kappa$", fontsize=8.5)
    cb2.outline.set_linewidth(0.4)
    cb2.ax.yaxis.set_major_locator(plt.MaxNLocator(5)); cb2.minorticks_off()
    S.save(fig, "fig_field", a.out)


if __name__ == "__main__":
    main()
