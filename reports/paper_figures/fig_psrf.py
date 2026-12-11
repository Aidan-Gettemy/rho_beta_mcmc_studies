"""PSRF of every entry against forward solves per chain: naive block-pCN (left) and curve sampler (right),
side by side on a shared R-hat axis (paper Figure 3, fig:e1_psrf).

theta modes in soft grey; log beta, log rho and the maximum over entries in colour, each with a dot where it
first falls below 1.2 and a dashed vertical line to the top of the axes. The legend gives the crossing in
millions of solves, or "not reached".

Data (in the repo):
  runs/cluster_kle/tables/e1_blocked/mpsrf_all_burn_matched.csv   (window from the same solves as E4's)
  runs/cluster_kle_sig2e3/tables/e4_sampler_ab/mpsrf_all.csv
  + each run's mpsrf_summary.json (solves per iteration)

    python reports/paper_figures/fig_psrf.py            -> paper_figures/fig_psrf.pdf
"""
import argparse
import csv
import json
import os

import numpy as np

import paper_style as S
import matplotlib.pyplot as plt

M = 1e6


def read(root, exp, name):
    p = S.need(os.path.join(root, "tables", exp, name),
               "written by reports/report_e1_vs_e4.py / reports/report_mpsrf.py")
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    with open(os.path.join(root, "tables", exp, "mpsrf_summary.json"), encoding="utf-8") as f:
        spi = json.load(f)["solves_per_iteration"]
    data = np.array(rows[1:], float)
    return rows[0], data, data[:, 0] * spi / M


def panel(ax, head, data, x, tag):
    names = head[3:]
    for i, nm in enumerate(names):
        if nm.startswith("θ"):
            ax.plot(x, data[:, 3 + i], color=S.C_GREY, lw=0.45, alpha=0.6, zorder=2)
    ax.plot([], [], color=S.C_GREY, lw=1, label=r"$\theta_1$ to $\theta_{57}$")
    tracked = [(r"$\log\beta$", S.C_BETA, data[:, 3 + names.index("logβ")] if "logβ" in names else None, 1.8, "-"),
               (r"$\log\rho$", S.C_RHO, data[:, 3 + names.index("logρ")] if "logρ" in names else None, 1.8, "-"),
               ("max", S.C_MAX, data[:, 2], 1.1, (0, (1.2, 1.2)))]
    summary = {}
    for lab, col, y, lw, ls in tracked:
        if y is None:
            continue
        xc = S.first_below(x, y)
        S.crossing_marker(ax, xc, col)
        txt = f"{xc:.2f}M" if xc is not None else "not reached"
        ax.plot(x, y, color=col, lw=lw, ls=ls, zorder=4, label=f"{lab} ({txt})")
        summary[lab] = xc
    S.threshold_line(ax)
    ax.set_xlabel("forward solves per chain (millions)")
    S.grid(ax)
    S.boxed_legend(ax, loc="upper right")
    print(tag, {k: (None if v is None else round(v, 3)) for k, v in summary.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1-root", default=os.path.join(S.REPO, "runs", "cluster_kle"))
    ap.add_argument("--e1-exp", default="e1_blocked")
    ap.add_argument("--e1-csv", default="mpsrf_all_burn_matched.csv")
    ap.add_argument("--e4-root", default=os.path.join(S.REPO, "runs", "cluster_kle_sig2e3"))
    ap.add_argument("--e4-exp", default="e4_sampler_ab")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    h1, d1, x1 = read(a.e1_root, a.e1_exp, a.e1_csv)
    h4, d4, x4 = read(a.e4_root, a.e4_exp, "mpsrf_all.csv")
    fig, axs = plt.subplots(1, 2, figsize=(S.FULL, 2.75), sharey=True)
    panel(axs[0], h1, d1, x1, "naive")
    panel(axs[1], h4, d4, x4, "curve")
    hi = max(np.nanmax(d1[:, 2]), np.nanmax(d4[:, 2])) * 1.1
    S.log_rhat_axis(axs[0], lo=0.95, hi=hi)
    axs[0].set_ylabel(r"$\hat R$")
    xmax = max(x1.max(), x4.max())
    for ax in axs:
        ax.set_xlim(0, xmax * 1.02)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    S.save(fig, "fig_psrf", a.out)


if __name__ == "__main__":
    main()
