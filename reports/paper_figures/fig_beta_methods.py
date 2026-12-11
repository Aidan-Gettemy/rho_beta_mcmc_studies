"""Six ways to get a posterior for beta (paper Figure 13, top panel; fig:beta_methods).

Median (dot) and 90% interval (bar) of beta on a log axis against the truth (dashed); right-hand columns give
sd(log beta), whether the interval covers the truth, and the extra PDE solves summed over all chains.
No title: the frozen state (rho*) and sigma_rel go in the caption. Same rows as reports/plot_beta_methods.py.

Data (in the repo): runs/cluster_kle_sig2e3/tables/e4_sampler_ab/{frozen_beta_pcn.json, frozen_rho.json}

    python reports/paper_figures/fig_beta_methods.py     -> paper_figures/fig_beta_methods.pdf
"""
import argparse
import json
import os

import paper_style as S
import matplotlib.pyplot as plt

RED, BLUE, GRAY = S.C_BETA, S.C_CURVE, "#7a8691"


def solves(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n:,}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default=os.path.join(S.REPO, "runs", "cluster_kle_sig2e3", "tables", "e4_sampler_ab"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = json.load(open(S.need(os.path.join(a.tables, "frozen_beta_pcn.json"), "written by reports/frozen_beta_pcn.py")))
    fs = R["frozen_state"]
    rows = [
        (r"curve prior at $\rho^*$", R["prior_at_rho_star"], fs["prior_log_beta_sd"], GRAY, "--"),
        (r"curve sampler, $\beta$ on the curve", R["hard_curve"], R["hard_curve"]["log_beta_sd"], RED, "0"),
        (r"frozen $(\rho^*,\theta^*)$, pCN on $\beta$", R["frozen_pcn"], R["frozen_pcn"]["log_beta_sd"], RED,
         solves(R["pde_solves"])),
        (r"frozen $(\rho^*,\theta^*)$, level split", R["level_swap_frozen"], R["level_swap_frozen"]["log_beta_sd"],
         BLUE, "0"),
        ("level split, all samples", R["level_swap_all"], R["level_swap_all"]["log_beta_sd"], BLUE, "0"),
    ]
    fr = os.path.join(a.tables, "frozen_rho.json")
    if os.path.exists(fr):
        F = json.load(open(fr))
        rows.insert(3, (r"frozen $\rho^*$, pCN on $\theta$ and $\beta$", F["beta"], F["log_beta_sd"], RED,
                        solves(F["pde_solves_total"])))
    truth = R["truth"]["beta"]
    n = len(rows)

    fig, ax = plt.subplots(figsize=(S.FULL, 0.34 * n + 0.75))
    for i, (lab, q, sd, col, ns) in enumerate(rows):
        y = n - 1 - i
        ax.plot([q["lo"], q["hi"]], [y, y], color=col, lw=3, solid_capstyle="round")
        ax.plot(q["median"], y, "o", ms=6, mfc=col, mec="white", mew=1.0, zorder=3)
        for x, t in ((1.04, f"{sd:.3f}"), (1.22, "yes" if q["covered"] else "no"), (1.36, ns)):
            ax.text(x, y, t, transform=ax.get_yaxis_transform(), va="center", fontsize=9)
    for x, h in ((1.04, r"sd$(\log\beta)$"), (1.22, "covers"), (1.36, "extra solves")):
        ax.text(x, n - 0.45, h, transform=ax.get_yaxis_transform(), fontsize=8.5, color="0.35", va="bottom")
    ax.axvline(truth, color="k", lw=1.0, ls="--", zorder=0)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xscale("log")
    lo = min(r[1]["lo"] for r in rows); hi = max(r[1]["hi"] for r in rows)
    ax.set_xlim(lo / 1.12, hi * 1.12)
    ticks = [t for t in (0.5, 1, 1.5, 2, 3, 4, 5, 7, 10) if lo / 1.12 <= t <= hi * 1.12]
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
    ax.set_xlabel(r"$\beta$")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.grid(ax, axis="x")
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(right=0.66)
    S.save(fig, "fig_beta_methods", a.out)


if __name__ == "__main__":
    main()
