"""Tracer problem, GLAM versus pCN (paper Figures 10 and 11). Same content as
reports/glam_study80k/re_trace_fig.py and mpsrf_blocks_fig.py, restyled at half text width with larger text.

  fig_re_trace.pdf       relative error of the concentration to the data, mean over the 24 chains, every
                         iteration (faint) and a 500-iteration rolling mean (bold)          (fig:tracer-re-trace)
  fig_mpsrf_blocks.pdf   MPSRF of each of the 12 subdomain blocks, window from iteration 40000; slowest block
                         bold, dashed verticals where blocks cross 1.2 (to the top of the axes); legend gives
                         the iteration by which every block has crossed                 (fig:tracer-mpsrf-trace)

Data (in the repo): runs/cluster/tables/e6_glam_<tag>/{re_trace.npz, mpsrf_curves.csv}
for tag in s80k_pcn, s80k_glam1 (GLAM current = SN), s80k_glam1_best (GLAM all = SA), s80k_glamN (GLAM multi).

    python reports/paper_figures/fig_glam_traces.py      -> paper_figures/fig_{re_trace,mpsrf_blocks}.pdf
"""
import argparse
import os

import numpy as np

import paper_style as S
import matplotlib.pyplot as plt
from brho.mpsrf import convergence_iteration

ARMS = [("pCN", "s80k_pcn", "#2a78d6"), ("GLAM current", "s80k_glam1", "#eb6834"),
        ("GLAM all", "s80k_glam1_best", "#1baf7a"), ("GLAM multi", "s80k_glamN", "#eda100")]
W = 500                                     # rolling-mean window (iterations)
SIZE = (S.HALF, 2.7)


def read_curves(path):
    with open(path) as f:
        rows = [ln for ln in f if not ln.startswith("#")]
    head = rows[0].strip().split(",")
    a = np.array([[float(x) for x in ln.strip().split(",")] for ln in rows[1:]])
    return a[:, head.index("iteration")], a[:, [head.index(f"block {b}") for b in range(12)]]


def iter_axis(ax):
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e4:g}"))
    ax.set_xlabel(r"iteration ($\times 10^4$)")


def re_trace(tables, out):
    fig, ax = plt.subplots(figsize=SIZE)
    for nm, tag, col in ARMS:
        z = np.load(S.need(os.path.join(tables, f"e6_glam_{tag}", "re_trace.npz"),
                           "written by experiments/s80k_re_trace.py on the cluster"))
        m = z["mean"].astype(float); it = np.arange(m.size)
        sm = np.convolve(m, np.ones(W) / W, mode="valid")
        ax.plot(it, m, color=col, lw=0.4, alpha=0.3, rasterized=True)
        ax.plot(it[W // 2: W // 2 + sm.size], sm, color=col, lw=1.6, label=nm)
    ax.set_yscale("log"); ax.set_ylabel("relative error")
    lo, hi = ax.get_ylim()
    t = [v for v in (0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4) if lo <= v <= hi]
    ax.set_yticks(t); ax.set_yticklabels([f"{v:g}" for v in t]); ax.minorticks_off()
    iter_axis(ax)
    S.grid(ax)
    S.boxed_legend(ax, loc="upper right")
    fig.tight_layout(pad=0.3)
    S.save(fig, "fig_re_trace", out)


def mpsrf_blocks(tables, out, level=S.LEVEL):
    fig, ax = plt.subplots(figsize=SIZE)
    for nm, tag, col in ARMS:
        it, B = read_curves(S.need(os.path.join(tables, f"e6_glam_{tag}", "mpsrf_curves.csv"),
                                   "written by experiments/glam_mpsrf.py on the cluster"))
        slow = int(np.nanargmax(B[-1]))
        for b in range(B.shape[1]):
            if b != slow:
                ax.plot(it, B[:, b], color=col, lw=0.7, alpha=0.25)
        cr = [convergence_iteration(it, B[:, b], level, ignore_first=0) for b in range(B.shape[1])]
        done = [c for c in cr if c is not None]
        for c in done:
            ax.axvline(c, color=col, ls="--", lw=0.6, alpha=0.35)
        last = max(done) if len(done) == len(cr) else None
        ax.plot(it, B[:, slow], color=col, lw=1.8,
                label=f"{nm} ({int(last)})" if last is not None else f"{nm} (not reached)")
        S.crossing_marker(ax, last, col, level, lw=1.2)
    S.threshold_line(ax, level)
    ax.axhline(1.0, color=S.C_THRESH, lw=1.0)
    ax.set_xlim(40000, 100000)
    S.log_rhat_axis(ax, ticks=(1, 1.2, 2, 5, 10, 30, 100, 300), lo=0.95, hi=300)
    iter_axis(ax)
    ax.set_ylabel(r"$\hat R$")
    S.grid(ax)
    S.boxed_legend(ax, loc="upper right", fontsize=7.5)
    fig.tight_layout(pad=0.3)
    S.save(fig, "fig_mpsrf_blocks", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default=os.path.join(S.REPO, "runs", "cluster", "tables"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    re_trace(a.tables, a.out)
    mpsrf_blocks(a.tables, a.out)


if __name__ == "__main__":
    main()
