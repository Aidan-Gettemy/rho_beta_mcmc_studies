"""MPSRF of each of the 12 subdomain blocks over the iterations for pCN, GLAM current (arm 2), GLAM all (arm 2b) and GLAM multi (arm 3),
from tables/e6_glam_<tag>/mpsrf_curves.csv (written by experiments/glam_mpsrf.py --dims block:0 ... block:11 --start-iteration 40000).
The window of every point starts at iteration 40000 and grows (the group's MATLAB convention, brho/mpsrf.py).
One colour per method; the block with the highest MPSRF at the last iteration (the slowest block) is bold, the other eleven semi-transparent.
Dashed vertical lines mark where each block first crosses the level (default 1.2); the legend gives the last of them, i.e. the iteration
by which every block has crossed ('not reached' when some block has not crossed by the end of the run).
    python mpsrf_blocks_fig.py [--tables DIR] [--level 1.2] [--out fig_mpsrf_blocks.png]"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from brho.mpsrf import convergence_iteration  # noqa: E402

ARMS = [("pCN", "s80k_pcn", "#2a78d6"), ("GLAM current", "s80k_glam1", "#eb6834"), ("GLAM all", "s80k_glam1_best", "#1baf7a"),
        ("GLAM multi", "s80k_glamN", "#eda100")]
INK, GRID = "#333333", "#dddddd"


def read_curves(path):
    """-> iteration (n,), (n, 12) MPSRF of blocks 0..11 (NaN where the window is too short)."""
    with open(path) as f:
        rows = [ln for ln in f if not ln.startswith("#")]
    head = rows[0].strip().split(",")
    a = np.array([[float(x) for x in ln.strip().split(",")] for ln in rows[1:]])
    cols = [head.index(f"block {b}") for b in range(12)]
    return a[:, head.index("iteration")], a[:, cols]


def crossings(it, B, level):
    """First crossing below `level` of every block (None if it never crosses)."""
    return [convergence_iteration(it, B[:, b], level, ignore_first=0) for b in range(B.shape[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=os.path.join(ROOT, "runs", "cluster", "tables"))
    ap.add_argument("--level", type=float, default=1.2)
    ap.add_argument("--out", default="fig_mpsrf_blocks.png")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    summary = {}
    for nm, tag, col in ARMS:
        it, B = read_curves(os.path.join(a.tables, f"e6_glam_{tag}", "mpsrf_curves.csv"))
        slow = int(np.nanargmax(B[-1]))                                        # slowest block = highest MPSRF at the last iteration
        for b in range(B.shape[1]):
            if b != slow:
                ax.plot(it, B[:, b], color=col, lw=0.9, alpha=0.25)
        cr = crossings(it, B, a.level)
        done = [c for c in cr if c is not None]
        for c in done:
            ax.axvline(c, color=col, ls="--", lw=0.7, alpha=0.35)
        last = max(done) if len(done) == len(cr) else None
        label = f"{nm} ({int(last)})" if last is not None else f"{nm} (not reached)"
        ax.plot(it, B[:, slow], color=col, lw=2.2, label=label)
        if last is not None:
            ax.axvline(last, color=col, ls="--", lw=1.3)
            ax.plot([last], [a.level], "o", color=col, ms=5)
        summary[nm] = dict(slowest_block=slow, crossings=cr, last=last)
    ax.axhline(a.level, color="#e03030", ls=":", lw=1.2)
    ax.axhline(1.0, color="#e03030", lw=1.2)
    ax.set_yscale("log"); ax.set_ylim(0.95, 300); ax.set_xlim(40000, 100000)
    ax.set_yticks([1, 1.2, 2, 5, 10, 30, 100, 300]); ax.set_yticklabels(["1", "1.2", "2", "5", "10", "30", "100", "300"])
    ax.set_xlabel("Iteration"); ax.set_ylabel(r"MPSRF $\hat{R}$")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=True, fontsize=8, loc="upper right", edgecolor=GRID)
    fig.tight_layout(); fig.savefig(a.out, dpi=200)
    for k, v in summary.items():
        print(k, v)
    print("written", a.out)


if __name__ == "__main__":
    main()
