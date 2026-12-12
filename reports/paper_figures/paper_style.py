"""Shared style for the beta-rho paper figures (Figures 1 and 2 set it; every paper figure script imports this).

  * Computer Modern serif text (cmr10 + cm mathtext), 8-9.5 pt, at the size the figure prints
  * vector PDF (+ a 300 dpi PNG preview); include the PDF unscaled: \\includegraphics{...pdf}
  * boxed legends (thin dark frame, opaque white fill)
  * jet colour map, smooth (contourf / bicubic) for fields
  * no titles on line plots: the caption says what each panel is

The paper's text width is 7.5 in (0.5 in margins); full-width figures are drawn at FULL = 7.0 in,
half-width ones at HALF = 3.45 in so two fit side by side.

Paths: REPO is the repository root, OUT (paper_figures/) holds the figures, DATA (paper_figures/data/) the
compact data written by extract_cluster.py for figures whose raw chains stay on the cluster.
"""
import os
import sys

# Cap BLAS/OpenMP threads before NumPy loads: unset, OpenBLAS starts one thread per core and fails on a
# login node's memory limit ("OpenBLAS error: Memory allocation still failed").
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
OUT = os.environ.get("PAPER_FIG_OUT", os.path.join(REPO, "paper_figures"))
DATA = os.path.join(OUT, "data")

FULL, HALF = 7.0, 3.45            # inches
LEVEL = 1.2                       # R-hat threshold

# colours shared across figures
C_NAIVE = "#c08a2e"               # naive block-pCN (E1)
C_CURVE = "#2a6f97"               # curve sampler (E4, moves A+B)
C_BETA = "#b0563f"                # log beta
C_RHO = "#2a6f97"                 # log rho
C_MAX = "k"                       # max over entries
C_GREY = "#9aa5ae"                # theta modes, bands
C_THRESH = "#d62728"              # R-hat = 1.2 line (red dotted, as in the MATLAB figures)
C_TRUTH = "k"
C_BAND = "#7fa8d0"
C_SLICE_MEAN = "#1f4e9c"

RC = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
    "lines.linewidth": 1.4, "legend.handlelength": 1.8, "legend.borderpad": 0.4,
    "legend.labelspacing": 0.3, "legend.handletextpad": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "standard", "pdf.fonttype": 42,
}
plt.rcParams.update(RC)


def boxed_legend(ax_or_fig, *args, **kw):
    """Legend with the paper's frame: thin dark-grey box, square corners, opaque white."""
    opts = dict(frameon=True, fancybox=False, edgecolor="0.3", framealpha=1.0)
    opts.update(kw)
    leg = ax_or_fig.legend(*args, **opts)
    leg.get_frame().set_linewidth(0.6)
    return leg


def grid(ax, axis="both"):
    ax.grid(color="0.9", lw=0.5, axis=axis)
    ax.set_axisbelow(True)


def log_rhat_axis(ax, ticks=(1, 1.2, 1.5, 2, 3, 5, 10, 20, 50, 100, 300), lo=None, hi=None):
    """Log y axis with plain tick labels (1, 1.2, 2, ...)."""
    ax.set_yscale("log")
    if lo is not None or hi is not None:
        ax.set_ylim(lo, hi)
    a, b = ax.get_ylim()
    t = [x for x in ticks if a <= x <= b]
    ax.set_yticks(t)
    ax.set_yticklabels([f"{x:g}" for x in t])
    ax.minorticks_off()


def crossing_marker(ax, x, color, level=LEVEL, lw=1.0):
    """Dot where a curve first falls below `level`, with a dashed vertical line up to the top of the axes
    (the MPSRF-tracking style of the GLAM figures). x=None draws nothing."""
    if x is None:
        return
    ax.axvline(x, color=color, ls="--", lw=lw, zorder=1)
    ax.plot([x], [level], "o", color=color, ms=3.5, zorder=5, clip_on=False)


def threshold_line(ax, level=LEVEL):
    ax.axhline(level, color=C_THRESH, ls=":", lw=1.1, zorder=1)


def first_below(x, y, level=LEVEL):
    """First x where y falls below level, interpolated linearly between the bracketing points (None if never)."""
    y = np.asarray(y, float)
    idx = np.flatnonzero(y < level)
    if len(idx) == 0:
        return None
    j = int(idx[0])
    if j == 0:
        return float(x[0])
    x0, x1, y0, y1 = x[j - 1], x[j], y[j - 1], y[j]
    return float(x0 + (level - y0) * (x1 - x0) / (y1 - y0))


def save(fig, name, out=None):
    """Write <out or OUT>/<name>.pdf and .png (300 dpi preview)."""
    d = out or OUT
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    fig.savefig(p + ".pdf")
    fig.savefig(p + ".png", dpi=300)
    plt.close(fig)
    print("wrote", os.path.relpath(p + ".pdf", REPO))
    return p + ".pdf"


def need(path, how):
    """Exit with a clear message when a data file is missing (no stand-in is ever drawn)."""
    if not os.path.exists(path):
        raise SystemExit(f"missing {os.path.relpath(path, REPO)}\n  -> {how}")
    return path


def plain_log_ticks(ax, axis="y", candidates=(0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100)):
    """Plain-number tick labels (1.5, 2, 3, ...) on a log axis, keeping those inside the current limits."""
    lo, hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    t = [v for v in candidates if lo <= v <= hi]
    if axis == "y":
        ax.set_yticks(t); ax.set_yticklabels([f"{v:g}" for v in t])
    else:
        ax.set_xticks(t); ax.set_xticklabels([f"{v:g}" for v in t])
    ax.minorticks_off()
