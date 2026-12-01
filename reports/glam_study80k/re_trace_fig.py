"""Overlay of the per-iteration relative error of the concentration to the data (mean over the 24 chains) for pCN, one anchor, one anchor with
memory and many anchors, from tables/e6_glam_<tag>/re_trace.npz (written by experiments/s80k_re_trace.py on the cluster).
    python re_trace_fig.py [--tables DIR] [--masked]        writes fig_re_trace.png"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ARMS = [("1", "pCN", "s80k_pcn", "#2a78d6"), ("2", "one anchor", "s80k_glam1", "#eb6834"), ("2b", "one anchor + memory", "s80k_glam1_best", "#1baf7a"),
        ("3", "many anchors", "s80k_glamN", "#eda100"), ("4", "one anchor + mask", "s80k_glam1_mask", "#e87ba4"),
        ("5", "many anchors + mask", "s80k_glamN_mask", "#008300")]
INK, GRID = "#333333", "#dddddd"
W = 500                                                                      # rolling-mean window (iterations)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=os.path.join(ROOT, "runs", "cluster", "tables"))
    ap.add_argument("--masked", action="store_true", help="also draw the two masked arms")
    ap.add_argument("--out", default="fig_re_trace.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.7), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for k, (arm, nm, tag, col) in enumerate(ARMS):
        if k >= 4 and not a.masked:
            continue
        z = np.load(os.path.join(a.tables, f"e6_glam_{tag}", "re_trace.npz"))
        m, it = z["mean"].astype(float), np.arange(z["mean"].size)
        sm = np.convolve(m, np.ones(W) / W, mode="valid")                      # rolling mean over W iterations
        xs = it[W // 2: W // 2 + sm.size]
        for j, (axis, lo) in enumerate(((ax[0], 0), (ax[1], 50000))):
            axis.plot(it[it >= lo], m[it >= lo], color=col, lw=0.4, alpha=0.3)                       # every iteration
            axis.plot(xs[xs >= lo], sm[xs >= lo], color=col, lw=1.5, label=f"{arm} {nm}" if j == 0 else None)
    ax[0].set_yscale("log"); ax[0].set_ylabel("relative error of the concentration to the data\n(mean over the 24 chains)")
    for axis in ax:
        axis.set_xlabel("iteration"); axis.grid(color=GRID, lw=0.6)
    ax[1].set_title("last 50 000 iterations", fontsize=8.5, color=INK)
    ax[0].text(0.03, 0.04, f"thick: rolling mean over {W} iterations; thin: every iteration", transform=ax[0].transAxes, fontsize=7.5, color="#555555")
    ax[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(a.out, dpi=200)
    print("written", a.out)


if __name__ == "__main__":
    main()
