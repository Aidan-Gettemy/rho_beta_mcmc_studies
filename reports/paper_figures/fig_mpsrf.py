"""MPSRF of the 57 KLE coefficients theta at equal cost: naive block-pCN against the curve sampler
(paper Figure 4, fig:mpsrf-naive-vs-curve).

No title (the caption carries it). y label R-hat; the dashed vertical line marks where the curve sampler's
MPSRF first falls below 1.2, labelled in the plot; the grey dashed line is the common burn-in end.

Data (in the repo):
  runs/cluster_kle/tables/e1_blocked/mpsrf_theta_burn_matched.csv, mpsrf_burn_matched.json, mpsrf_summary.json
  runs/cluster_kle_sig2e3/tables/e4_sampler_ab/mpsrf_theta.csv, mpsrf_summary.json

    python reports/paper_figures/fig_mpsrf.py           -> paper_figures/fig_mpsrf.pdf
"""
import argparse
import csv
import json
import os

import numpy as np

import paper_style as S
import matplotlib.pyplot as plt

M = 1e6


def rd_json(*p):
    with open(S.need(os.path.join(*p), "written by reports/report_e1_vs_e4.py"), encoding="utf-8") as f:
        return json.load(f)


def rd_curve(root, exp, name):
    p = S.need(os.path.join(root, "tables", exp, name), "written by reports/report_e1_vs_e4.py")
    with open(p, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return np.array(rows[1:], float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1-root", default=os.path.join(S.REPO, "runs", "cluster_kle"))
    ap.add_argument("--e1-exp", default="e1_blocked")
    ap.add_argument("--e4-root", default=os.path.join(S.REPO, "runs", "cluster_kle_sig2e3"))
    ap.add_argument("--e4-exp", default="e4_sampler_ab")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    s1 = rd_json(a.e1_root, "tables", a.e1_exp, "mpsrf_summary.json")
    s4 = rd_json(a.e4_root, "tables", a.e4_exp, "mpsrf_summary.json")
    bm = rd_json(a.e1_root, "tables", a.e1_exp, "mpsrf_burn_matched.json")
    th1 = rd_curve(a.e1_root, a.e1_exp, "mpsrf_theta_burn_matched.csv")
    th4 = rd_curve(a.e4_root, a.e4_exp, "mpsrf_theta.csv")
    x1 = th1[:, 0] * s1["solves_per_iteration"] / M
    x4 = th4[:, 0] * s4["solves_per_iteration"] / M

    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    ax.plot(x1, th1[:, 1], color=S.C_NAIVE, lw=1.8,
            label=f"naive block-pCN, final {th1[-1, 1]:.2f}")
    ax.plot(x4, th4[:, 1], color=S.C_CURVE, lw=1.8,
            label=f"curve sampler, final {th4[-1, 1]:.2f}")
    ax.axvline(bm["e4_window_start_solves"] / M, color="0.45", lw=1.3, ls="--", label="burn-in end")
    it_c = s4["theta"].get("mpsrf_convergence_iteration")
    if it_c:
        xc = it_c * s4["solves_per_iteration"] / M
        S.crossing_marker(ax, xc, S.C_CURVE, lw=1.3)
        ax.text(xc, 0.97, f" curve sampler\n $\\hat R<{S.LEVEL}$ at {xc:.2f}M solves", color=S.C_CURVE,
                fontsize=9.5, va="top", ha="left", transform=ax.get_xaxis_transform())
        print(f"curve sampler crosses {S.LEVEL} at {xc:.3f}M solves")
    ax.axhline(S.LEVEL, color=S.C_THRESH, ls=":", lw=1.4)
    S.log_rhat_axis(ax, lo=0.95, hi=max(th1[:, 1].max(), th4[:, 1].max()) * 1.1)
    ax.set_xlim(0, max(x1.max(), x4.max()) * 1.02)
    ax.set_xlabel("forward solves per chain (millions)")
    ax.set_ylabel(r"$\hat R$")
    S.grid(ax)
    S.boxed_legend(ax, loc="center right", fontsize=8.5)
    fig.tight_layout(pad=0.3)
    S.save(fig, "fig_mpsrf", a.out)


if __name__ == "__main__":
    main()
