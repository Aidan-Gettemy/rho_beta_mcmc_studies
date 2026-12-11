"""Figure 2 of the beta-rho paper: the offline curve beta_bar(rho), the 5-95% band of the per-realization levels
beta_i, the curve-sampler posterior and the truth, as one panel drawn at its printed size.

The figure is drawn at 4.6 x 3.1 in and should be included with no scaling
(\\includegraphics{fig_curve_paper.pdf}) so the 8-9 pt text prints at that size.

The posterior is drawn one of two ways:
  * from the chain checkpoints (kept_rho, kept_beta), as in report_e4_joint.py:
        python fig_curve_paper.py --chains '/path/to/results/e4_sampler_ab/chain*.npz'
  * without them (the checkpoints are not in the repo), from tables/<exp>/e4_stats.csv: the stretch of the curve
    between the 5% and 95% posterior quantiles of rho. Because the curve sampler
    sets beta = beta_bar(rho), every sample lies on this stretch of the curve.
        python fig_curve_paper.py

    python fig_curve_paper.py --run runs/cluster_kle_sig2e3 --exp e4_sampler_ab --out path/fig_curve_paper
"""
import argparse
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from brho.curve import BetaCurve  # noqa: E402

C_CURVE, C_BAND, C_POST = "#2b5d8a", "#7fa8d0", "#c0504d"
WIDTH, HEIGHT = 4.6, 3.1           # inches, the size it prints at

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 8.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
})


def rho_quantiles(path):
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["quantity"] == "rho":
                return float(row["q05"]), float(row["median"]), float(row["q95"])
    raise ValueError(f"no rho row in {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=os.path.join(REPO, "runs", "cluster_kle_sig2e3"))
    ap.add_argument("--exp", default="e4_sampler_ab")
    ap.add_argument("--chains", help="glob of chain checkpoints; draws the samples themselves")
    ap.add_argument("--rho-max", type=float, default=5.0)
    ap.add_argument("--out", help="output path without extension (default: <run>/figures/<exp>/fig_curve_paper)")
    a = ap.parse_args()

    res = os.path.join(a.run, "results", a.exp)
    curve = BetaCurve.load(os.path.join(res, "curve.npz"))
    t = np.load(os.path.join(res, "truth.npz"))
    Kstar = float(t["keff_obs"])
    rho_t, beta_t = float(t["rho_true"]), float(t["beta_true"])
    rho_max = min(a.rho_max, curve.rho_max)

    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))
    b = curve.band(Kstar)
    keep = b["rho"] <= rho_max + 1e-12
    ax.fill_between(b["rho"][keep], b["q05"][keep], b["q95"][keep], color=C_BAND, alpha=0.3, lw=0,
                    label=r"$5\!-\!95\%$ of $\beta_i$")
    rr = np.linspace(0, rho_max, 400)
    ax.plot(rr, curve.beta_bar(rr, Kstar), color=C_CURVE, lw=1.4, label=r"$\bar\beta(\rho)$")

    if a.chains:
        rho, beta = [], []
        for p in sorted(glob.glob(a.chains)):
            with np.load(p) as z:
                rho.append(z["kept_rho"]); beta.append(z["kept_beta"])
        rho, beta = np.concatenate(rho), np.concatenate(beta)
        ax.plot(rho, beta, ".", color=C_POST, ms=1.5, alpha=0.4, rasterized=True, label="posterior samples")
    else:
        q05, _, q95 = rho_quantiles(os.path.join(a.run, "tables", a.exp, "e4_stats.csv"))
        rs = np.linspace(q05, q95, 100)
        ax.plot(rs, curve.beta_bar(rs, Kstar), color=C_POST, lw=4, solid_capstyle="butt", zorder=4,
                label=r"posterior, $5\!-\!95\%$ of $\rho$")
    ax.plot(rho_t, beta_t, marker="*", ms=12, mfc="yellow", mec="k", mew=0.7, ls="none", zorder=6, label="truth")

    ax.set_yscale("log")
    ax.set_xlim(0, rho_max)
    ax.set_xlabel(r"$\rho$"); ax.set_ylabel(r"$\beta$")
    ax.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="0.3", framealpha=1.0,
              borderpad=0.5, handlelength=1.8)
    fig.tight_layout(pad=0.3)

    out = a.out or os.path.join(a.run, "figures", a.exp, "fig_curve_paper")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=300)
    print("wrote", out + ".pdf", "and .png")


if __name__ == "__main__":
    main()
