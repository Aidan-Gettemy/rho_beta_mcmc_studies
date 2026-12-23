"""
Figures of the redesigned Appendix A.12 (docs/grid_and_comparison_redesign.md), in the style of the current
appendix figures (experiments/make_appendix_figures.py: filled contours, jet, shared colour bars).

  a12_grid_reference.png   reference log-permeability and pressure on the finest grid available, observations marked
  a12_grid_posteriors.png  posterior mean (top) and sd (bottom) of log kappa on every grid available
  a12_cmp_means_one.png    one coefficient at a time (step size per coefficient): posterior mean and its
                           difference from the global all-at-once posterior (G-all = grid-n32)
  a12_cmp_means_all.png    the same for the all-at-once samplers
  a12_cmp_sd.png           posterior sd of log kappa of all 18 samplers (rows: field, columns: update)
  a12_cmp_conv.png         iterations until MPSRF < 1.2, 64 chains (bars) and the range over 8 groups of 8 (lines)

Usage: python experiments/make_a12_figures.py [--out figures/appendix]
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_appendix_figures import TICK, LAB, TITLE, cbar, cplot, lim, save

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(REPO, "runs", "a12_2026-12")
FIELD_LAB = {"G": "Global", "U": "Unprojected", "P": "Projected", "A": "Averaged"}
UPD = [("all", "all at once"), ("one", "one coef.,\nshared step"), ("one64", "one coef.,\nstep per coef."),
       ("sub1", "one subdomain,\nshared step"), ("sub16", "one subdomain,\nstep per subdomain")]
T39 = "-t39"          # subdomain arms rerun at the experiment-three target (39%); the 50% runs stay as a comparison


def sub39(u):
    return u + T39 if u.startswith("sub") else u


def run_dir(arm):
    if arm == "G-all":
        return os.path.join(ROOT, "grid", "grid-n32")
    return os.path.join(ROOT, "grid" if arm.startswith("grid") else "compare", arm)


def have(arm):
    return os.path.exists(os.path.join(run_dir(arm), "post.json"))


def fields(arm):
    return np.load(os.path.join(run_dir(arm), "fields.npz"))


def post(arm):
    return json.load(open(os.path.join(run_dir(arm), "post.json")))


def obs_xy(obs, n):
    obs = np.asarray(obs)
    return (obs // n + 0.5) / n, (obs % n + 0.5) / n          # cell index = ix * n + iy


def grid_figs(out):
    grids = [n for n in (32, 64, 128) if have(f"grid-n{n}")]
    nf = grids[-1]
    f = fields(f"grid-n{nf}")
    fig = plt.figure(figsize=(7.4, 3.3))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.05, 0.55, 1, 0.05], wspace=0.08)
    ax = fig.add_subplot(gs[0, 0]); cs = cplot(ax, f["eta_true"], *lim([f["eta_true"]], sym=True), nf)
    ax.set_title(r"Reference $\log\kappa$")
    cbar(fig, cs, fig.add_subplot(gs[0, 1]), r"$\log\kappa$")
    ax = fig.add_subplot(gs[0, 3]); cs = cplot(ax, f["p_true"], *lim([f["p_true"]]), nf)
    x, y = obs_xy(f["obs"], nf); ax.plot(x, y, "k.", ms=1.2)
    ax.set_title("Reference pressure")
    cbar(fig, cs, fig.add_subplot(gs[0, 4]), "pressure")
    save(fig, out, "a12_grid_reference")
    F = {n: fields(f"grid-n{n}") for n in grids}
    ml = lim([F[n]["mean"] for n in grids] + [f["eta_true"]], sym=True)
    sl = lim([F[n]["sd"] for n in grids])
    fig = plt.figure(figsize=(7.4, 5.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.06], wspace=0.20, hspace=0.22)
    for j, n in enumerate(grids):
        ax = fig.add_subplot(gs[0, j]); c1 = cplot(ax, F[n]["mean"], *ml, n)
        ax.set_title(rf"${n}\times{n}$" "\n" rf"({n * 0.1:.1f} cells per $\ell$)", fontsize=TICK); ax.set_xticklabels([])
        ax2 = fig.add_subplot(gs[1, j]); c2 = cplot(ax2, F[n]["sd"], *sl, n)
        if j:
            ax.set_yticklabels([]); ax2.set_yticklabels([])
        else:
            ax.set_ylabel("mean", fontsize=LAB); ax2.set_ylabel("sd", fontsize=LAB)
    cbar(fig, c1, fig.add_subplot(gs[0, 3]), r"mean $\log\kappa$")
    cbar(fig, c2, fig.add_subplot(gs[1, 3]), r"sd of $\log\kappa$")
    save(fig, out, "a12_grid_posteriors")


def means_fig(out, name, arms, ref="G-all"):
    F = {a: fields(a) for a in arms}
    g = fields(ref)["mean"]
    lk = lim([F[a]["mean"] for a in arms] + [g], 0.5, 99.5, sym=True)
    msm = [a for a in arms if not a.startswith("G")]
    dl = lim([F[a]["mean"] - g for a in msm], sym=True)
    fig = plt.figure(figsize=(7.4, 4.3))
    gs = fig.add_gridspec(2, len(arms) + 1, width_ratios=[1] * len(arms) + [0.06], wspace=0.20, hspace=0.22)
    for j, a in enumerate(arms):
        isg = a.startswith("G")
        ax = fig.add_subplot(gs[0, j]); cs = cplot(ax, F[a]["mean"], *lk, 32, cuts=0 if isg else 4)
        ax.set_title(FIELD_LAB[a[0]])
        ax.set_xticklabels([]) if j else None
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("mean", fontsize=LAB)
        if not isg:
            ax2 = fig.add_subplot(gs[1, j]); cd = cplot(ax2, F[a]["mean"] - g, *dl, 32, cuts=4)
            if j > 1:
                ax2.set_yticklabels([])
            else:
                ax2.set_ylabel("minus global", fontsize=LAB)
    cbar(fig, cs, fig.add_subplot(gs[0, -1]), r"mean $\log\kappa$")
    cbar(fig, cd, fig.add_subplot(gs[1, -1]), "difference")
    save(fig, out, name)


def sd_fig(out):
    rows = ["G", "U", "P", "A"]
    arm = lambda r, u: f"{r}-{sub39(u)}"
    present = [arm(r, u) for r in rows for u, _ in UPD if have(arm(r, u))]
    sl = lim([fields(a)["sd"] for a in present])
    fig = plt.figure(figsize=(9.6, 8.2))
    gs = fig.add_gridspec(4, 6, width_ratios=[1] * 5 + [0.06], wspace=0.12, hspace=0.30)
    cs = None
    for i, r in enumerate(rows):
        for j, (u, ulab) in enumerate(UPD):
            a = arm(r, u)
            if not have(a):
                continue
            ax = fig.add_subplot(gs[i, j])
            cs = cplot(ax, fields(a)["sd"], *sl, 32, cuts=0 if r == "G" else 4, ticks=False)
            if i == 0 or (r != "G" and i == 1 and u.startswith("sub")):
                ax.set_title(ulab + ("\n(39% target)" if u.startswith("sub") else ""), fontsize=TICK)
            if j == 0 or (r == "G" and False):
                ax.set_ylabel(FIELD_LAB[r], fontsize=LAB)
    cbar(fig, cs, fig.add_subplot(gs[:, -1]), r"sd of $\log\kappa$")
    save(fig, out, "a12_cmp_sd")


def conv_fig(out):
    order = ["G-all", "G-one", "G-one64"] + [f"{r}-{v}" for r in "UPA" for u, _ in UPD
                                             for v in ((u, u + T39) if u.startswith("sub") else (u,))]
    order = [a for a in order if have(a)]
    tgt = lambda a: (", 39%" if a.endswith(T39) else ", 50%") if "-sub" in a else ""
    lab = {a: f"{FIELD_LAB[a[0]]}, " + dict(UPD)[a.split('-')[1]].replace(",\n", ", ").replace("\n", " ") + tgt(a)
           for a in order}
    fig, ax = plt.subplots(figsize=(7.4, 7.4))
    y = np.arange(len(order))[::-1]
    for yi, a in zip(y, order):
        p = post(a)
        col = "#555555" if a.startswith("G") else "#00509b"
        r8 = p.get("crossing_8x8_range")
        n8 = p.get("n_groups_crossed", 0)
        if p["crossing_64"] is None:
            v = p["n_iter"] / 1e3
            ax.barh(yi, v, color="white", edgecolor=col, hatch="//")
            right, txt = v, f"> {v:.0f}k, not crossed"
        else:
            v = p["crossing_64"] / 1e3
            ax.barh(yi, v, color=col)
            right, txt = v, f"{v:.0f}k"
        if r8:
            ax.plot([r8[0] / 1e3, r8[1] / 1e3], [yi, yi], color="k", lw=1.4, solid_capstyle="butt")
            ax.plot([p["crossing_8x8_median"] / 1e3], [yi], "k|", ms=9, mew=1.6)
            right = max(right, r8[1] / 1e3)
        txt += f"   [{n8}/8]"
        ax.text(right * 1.08, yi, txt, va="center", fontsize=TICK - 2)
    ax.set_xscale("log")
    ax.set_yticks(y); ax.set_yticklabels([lab[a] for a in order], fontsize=TICK - 1)
    ax.set_xlabel(r"iterations until $\hat{R}<1.2$ ($\times10^3$, log scale); bars: 64 chains, lines: range and median over"
                  "\n" r"the 8-chain groups that crossed, [k/8]: number of groups that crossed before the run stopped")
    ax.set_xlim(50, 20000)
    save(fig, out, "a12_cmp_conv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "figures", "appendix"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    grid_figs(a.out)
    means_fig(a.out, "a12_cmp_means_one", ["G-one64", "U-one64", "P-one64", "A-one64"])
    means_fig(a.out, "a12_cmp_means_all", ["G-all", "U-all", "P-all", "A-all"])
    sd_fig(a.out)
    conv_fig(a.out)


if __name__ == "__main__":
    main()
