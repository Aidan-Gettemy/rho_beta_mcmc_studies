"""Figures and tables for Appendices A.7, A.9 and A.10 of the MSM-with-projection paper.

All inputs are post-processed outputs already in the repository (no chains, no forward solves):

A.7 (experiment one at three likelihood widths; runs/ex2_msm_2026-12{,_p0_25,_p0_0625}/<arm>/post/fields.npz)
  a7_reference.png         reference log-permeability and pressure
  a7_fields_<width>.png    for sigma_R = eps, 2 eps, 4 eps: rows log-kappa mean, log-kappa sd, pressure mean, pressure sd;
                           columns global pCN, MSM 2x2, MSM 4x4 (all at once). Each row has one colour bar whose limits
                           are shared by all three widths (and, for the mean rows, by the reference figure).
  a7_stats.json            sd ratios next to interfaces / inside, used in the captions

A.9 (covariance correction; runs/msm_local_kle_2026-11/dd_end/l0.1/p/c_t<seed>/post/fields.npz)
  a9_references.png        reference log-permeability and pressure of truths 2026, 2027, 2028 (shared colour bars).
                           Truth 2026 is also the reference field of the variance recovery study (checked: identical).

A.10 grid study (runs/grid_arms_2026-11)
  a10_grid_reference.png   reference log-permeability and pressure on the 64x64 grid
  a10_grid_posteriors.png  posterior mean and sd of log-kappa on the three grids (same 128 observations)
  a10_grid_table.tex       settings-independent results table with the cost per 1,000 iterations
A.10 smoothing study (runs/paper_msm_2026-11)
  a10_smooth_reference.png reference log-permeability and pressure (16x16)
  a10_smooth_means.png     posterior mean of log-kappa of the all-at-once arms and its difference from global
  a10_smooth_conv.png      iterations until MPSRF < 1.2 (bar chart)
  a10_smooth_sd.png        posterior sd of log-kappa (shared colour bar)
  a10_smooth_table.tex     acceptance, step size, convergence, relative error, sd ratios, error against the truth

Usage: python experiments/make_appendix_figures.py [--out figures/appendix]
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(REPO, "runs")
TICK, LAB, TITLE = 11, 12, 12
plt.rcParams.update({"font.size": LAB, "axes.titlesize": TITLE, "xtick.labelsize": TICK, "ytick.labelsize": TICK})


def cplot(ax, f, vmin, vmax, n, levels=21, cuts=0, ticks=True):
    """Filled contour of a cell-centred field on the unit square; cuts = k draws the k x k subdomain interfaces."""
    x = np.r_[0.0, (np.arange(n) + 0.5) / n, 1.0]
    F = np.pad(np.asarray(f).reshape(n, n), 1, mode="edge")
    cs = ax.contourf(x, x, F.T, levels=np.linspace(vmin, vmax, levels), cmap="jet", extend="both")
    for t in np.arange(1, cuts) / max(cuts, 1):
        ax.axvline(t, color="k", ls="--", lw=0.9); ax.axhline(t, color="k", ls="--", lw=0.9)
    ax.set_aspect("equal")
    if ticks:
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"]); ax.set_yticklabels(["0", "0.5", "1"])
    else:
        ax.set_xticks([]); ax.set_yticks([])
    return cs


def cbar(fig, cs, cax, label):
    from matplotlib.ticker import MaxNLocator
    cb = fig.colorbar(cs, cax=cax)
    cb.set_label(label, fontsize=LAB); cb.ax.tick_params(labelsize=TICK)
    lo, hi = cs.levels[0], cs.levels[-1]
    t = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    cb.set_ticks(t[(t >= lo - 1e-12) & (t <= hi + 1e-12)])
    return cb


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def lim(arrs, lo_q=0.0, hi_q=100.0, sym=False):
    """Colour limits from percentiles of all arrays, widened outward to the nearest ticks of a 5-bin locator, so the
    colour bar starts and ends on a labelled round number."""
    from matplotlib.ticker import MaxNLocator
    a = np.concatenate([np.ravel(v) for v in arrs])
    lo, hi = np.percentile(a, lo_q), np.percentile(a, hi_q)
    if sym:
        m = max(abs(lo), abs(hi)); lo, hi = -m, m
    t = MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    return float(t[t <= lo + 1e-12].max()), float(t[t >= hi - 1e-12].min())


def interface_mask(n, k, width_cells=1):
    """Cells within width_cells of an interface of the k x k partition of an n x n grid."""
    c = np.arange(n)
    b = n // k
    near = np.zeros(n, bool)
    for j in range(1, k):
        near |= (c >= j * b - width_cells) & (c < j * b + width_cells)
    return (near[:, None] | near[None, :]).ravel()


def two_panel_reference(out, name, logk, p, n, lk_lim, p_lim, cuts=0):
    fig = plt.figure(figsize=(7.4, 3.3))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 0.05, 0.55, 1, 0.05], wspace=0.08)
    ax = fig.add_subplot(gs[0, 0]); cs = cplot(ax, logk, *lk_lim, n, cuts=cuts); ax.set_title(r"Reference $\log\kappa$")
    cbar(fig, cs, fig.add_subplot(gs[0, 1]), r"$\log\kappa$")
    ax = fig.add_subplot(gs[0, 3]); cs = cplot(ax, p, *p_lim, n, cuts=cuts); ax.set_title("Reference pressure")
    cbar(fig, cs, fig.add_subplot(gs[0, 4]), "pressure")
    save(fig, out, name)


# ----------------------------------------------------------------------------------------------------- A.7
A7_WIDTHS = [("eps", "ex2_msm_2026-12", r"$\sigma_R=\epsilon$"),
             ("2eps", "ex2_msm_2026-12_p0_25", r"$\sigma_R=2\epsilon$"),
             ("4eps", "ex2_msm_2026-12_p0_0625", r"$\sigma_R=4\epsilon$")]
A7_ARMS = [("ga", "Global pCN", 0), ("m2_a", r"MSM $2\times2$", 2), ("m4_a", r"MSM $4\times4$", 4)]


def a7(out):
    Z = {w: {a: np.load(os.path.join(RUNS, d, a, "post", "fields.npz")) for a, _, _ in A7_ARMS} for w, d, _ in A7_WIDTHS}
    for w, _, _ in A7_WIDTHS:                       # the data and the reference are the same at every width
        assert np.allclose(Z[w]["ga"]["logk_true"], Z["eps"]["ga"]["logk_true"])
    keys = [("post_logk_mean", r"$\log\kappa$", r"mean of $\log\kappa$"), ("post_logk_sd", r"$\log\kappa$", r"sd of $\log\kappa$"),
            ("post_p_mean", "pressure", "mean pressure"), ("post_p_sd", r"pressure ($\times10^{-3}$)", "sd of pressure")]
    for w in Z:                                     # pressure sd in units of 1e-3 for readable colour bars
        for a in Z[w]:
            Z[w][a] = dict(Z[w][a]); Z[w][a]["post_p_sd"] = 1e3 * Z[w][a]["post_p_sd"]
    ref = Z["eps"]["ga"]
    L = {}
    for k, _, _ in keys:
        arrs = [Z[w][a][k] for w, _, _ in A7_WIDTHS for a, _, _ in A7_ARMS]
        if k == "post_logk_mean": arrs.append(ref["logk_true"])
        if k == "post_p_mean": arrs.append(ref["p_true"])
        L[k] = lim(arrs, 0.5, 99.5) if k != "post_p_sd" else (0.0, lim(arrs, 0, 98)[1])
    L["post_p_mean"] = (0.0, 1.0)
    two_panel_reference(out, "a7_reference", ref["logk_true"], ref["p_true"], 32, L["post_logk_mean"], L["post_p_mean"])
    stats = {}
    for w, _, wlab in A7_WIDTHS:
        fig = plt.figure(figsize=(6.9, 8.9))
        gs = fig.add_gridspec(4, 4, width_ratios=[1, 1, 1, 0.06], wspace=0.16, hspace=0.30)
        for i, (k, clab, rlab) in enumerate(keys):
            for j, (a, alab, cuts) in enumerate(A7_ARMS):
                ax = fig.add_subplot(gs[i, j])
                cs = cplot(ax, Z[w][a][k], *L[k], 32, cuts=cuts)
                if i == 0: ax.set_title(alab)
                if j: ax.set_yticklabels([])
                if i < 3: ax.set_xticklabels([])
                if j == 0: ax.set_ylabel(rlab, fontsize=LAB)
            cbar(fig, cs, fig.add_subplot(gs[i, 3]), clab)
        save(fig, out, f"a7_fields_{w}")
        g = Z[w]["ga"]["post_logk_sd"]
        stats[w] = {}
        for a, _, cuts in A7_ARMS[1:]:
            m = interface_mask(32, cuts)
            r = Z[w][a]["post_logk_sd"] / g
            dp = Z[w][a]["post_p_mean"] - Z[w]["ga"]["post_p_mean"]
            stats[w][a] = dict(sd_ratio_all=float(r.mean()), sd_ratio_interfaces=float(r[m].mean()),
                               sd_ratio_inside=float(r[~m].mean()),
                               p_mean_rms_diff_rel=float(np.sqrt(np.mean(dp ** 2)) / np.sqrt(np.mean(Z[w]["ga"]["post_p_mean"] ** 2))),
                               p_sd_ratio=float((Z[w][a]["post_p_sd"] / Z[w]["ga"]["post_p_sd"]).mean()))
    stats["limits"] = {k: [float(v) for v in L[k]] for k in L}
    json.dump(stats, open(os.path.join(out, "a7_stats.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------------------- A.9
def a9(out):
    D = os.path.join(RUNS, "msm_local_kle_2026-11", "dd_end", "l0.1", "p")
    Z = {s: np.load(os.path.join(D, f"c_t{s}", "post", "fields.npz")) for s in (2026, 2027, 2028)}
    vr = os.path.join(REPO, "reports", "msm_precision_correction", "d6_64chains", "fields_corrected.npz")
    if os.path.exists(vr):
        assert np.array_equal(np.load(vr)["logk_true"], Z[2026]["logk_true"]), "VR truth differs from truth 2026"
    lk = lim([Z[s]["logk_true"] for s in Z], sym=True)
    pl = lim([Z[s]["p_true"] for s in Z])
    fig = plt.figure(figsize=(7.4, 5.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.06], wspace=0.20, hspace=0.18)
    for j, s in enumerate(Z):
        ax = fig.add_subplot(gs[0, j]); cs1 = cplot(ax, Z[s]["logk_true"], *lk, 32, cuts=4)
        ax.set_title(f"Truth {s}"); ax.set_xticklabels([])
        ax2 = fig.add_subplot(gs[1, j]); cs2 = cplot(ax2, Z[s]["p_true"], *pl, 32, cuts=4)
        if j: ax.set_yticklabels([]); ax2.set_yticklabels([])
    cbar(fig, cs1, fig.add_subplot(gs[0, 3]), r"$\log\kappa$")
    cbar(fig, cs2, fig.add_subplot(gs[1, 3]), "pressure")
    save(fig, out, "a9_references")


# ----------------------------------------------------------------------------------------------------- A.10
def a10_grid(out):
    G = os.path.join(RUNS, "grid_arms_2026-11")
    f = np.load(os.path.join(G, "arm2_fixed_n64", "post", "fields.npz"))
    two_panel_reference(out, "a10_grid_reference", f["logk_true"], f["p_true"], 64,
                        lim([f["logk_true"]], sym=True), lim([f["p_true"]]))
    # posterior mean and sd of log-kappa on the three grids (same 128 observations), one colour bar per row
    Fg = {n: np.load(os.path.join(G, f"arm2_fixed_n{n}", "post", "fields.npz")) for n in (16, 32, 64)}
    ml = lim([Fg[n]["run_logk_mean"] for n in Fg] + [f["logk_true"]], sym=True)
    sl = lim([Fg[n]["run_logk_sd"] for n in Fg])
    fig = plt.figure(figsize=(7.4, 5.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.06], wspace=0.20, hspace=0.22)
    for j, n in enumerate(Fg):
        ax = fig.add_subplot(gs[0, j]); c1 = cplot(ax, Fg[n]["run_logk_mean"], *ml, n)
        ax.set_title(rf"${n}\times{n}$ ({n * 0.2:.1f} cells per $\ell$)", fontsize=TICK); ax.set_xticklabels([])
        ax2 = fig.add_subplot(gs[1, j]); c2 = cplot(ax2, Fg[n]["run_logk_sd"], *sl, n)
        if j: ax.set_yticklabels([]); ax2.set_yticklabels([])
        else: ax.set_ylabel("mean", fontsize=LAB); ax2.set_ylabel("sd", fontsize=LAB)
    cbar(fig, c1, fig.add_subplot(gs[0, 3]), r"mean $\log\kappa$")
    cbar(fig, c2, fig.add_subplot(gs[1, 3]), r"sd of $\log\kappa$")
    save(fig, out, "a10_grid_posteriors")
    T = {(r["arm"], r["n"]): r for r in json.load(open(os.path.join(G, "compare", "table.json")))}
    lines = []
    for arm in ("arm2_fixed", "arm1_check"):
        for n in (16, 32, 64):
            r = T[(arm, n)]
            ms = 1e3 * r["sec"] / 100_000          # seconds per chain over 100,000 iterations -> ms per iteration
            lines.append(f"{n}$\\times${n} & {n * 0.2:.1f} & {r['n_obs']} & {r['s']:.4f} & {r['acc']:.2f} & "
                         f"{r['conv'] / 1e3:.1f}k & {r['sd']:.3f} & {r['err']:.3f} & {ms:.2f} \\\\")
        lines.append("\\midrule")
    with open(os.path.join(out, "a10_grid_table.tex"), "w") as fh:
        fh.write("\n".join(lines[:-1]) + "\n")


SMOOTH = [("e0_global_all", "Global, all at once", "global"),
          ("e1_global_one", "Global, one coefficient", "global"),
          ("e2_raw_all", "MSM unprojected, all at once", "msm"),
          ("e3_proj_all", "MSM projected, all at once", "msm"),
          ("e4_proj_one", "MSM projected, one coefficient", "msm"),
          ("e5_smooth_all", "MSM smoothed, all at once", "msm"),
          ("e6_smooth_one", "MSM smoothed, one coefficient", "msm"),
          ("e7_smooth_sub", "MSM smoothed, one subdomain", "msm")]


def smooth_band(n=16, half_width=0.1):
    c = (np.arange(n) + 0.5) / n
    near = np.abs(c - 0.5) < half_width
    return (near[:, None] | near[None, :]).ravel()


def a10_smooth(out):
    S = os.path.join(RUNS, "paper_msm_2026-11")
    F = {e: np.load(os.path.join(S, e, "post", "fields.npz")) for e, _, _ in SMOOTH}
    P = {e: json.load(open(os.path.join(S, e, "post", "post_summary.json"))) for e, _, _ in SMOOTH}
    truth, ptrue = F["e0_global_all"]["logk_true"], F["e0_global_all"]["p_true"]
    lk = lim([truth] + [F[e]["run_logk_mean"] for e, _, _ in SMOOTH], 0.5, 99.5)
    two_panel_reference(out, "a10_smooth_reference", truth, ptrue, 16, lk, lim([ptrue]), cuts=2)
    # posterior means of the all-at-once arms and their difference from global
    show = ["e0_global_all", "e2_raw_all", "e3_proj_all", "e5_smooth_all"]
    short = {"e0_global_all": "Global", "e2_raw_all": "Unprojected", "e3_proj_all": "Projected", "e5_smooth_all": "Smoothed"}
    g = F["e0_global_all"]["run_logk_mean"]
    dl = lim([F[e]["run_logk_mean"] - g for e in show[1:]], sym=True)
    fig = plt.figure(figsize=(7.4, 4.3))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.20, hspace=0.22)
    for j, e in enumerate(show):
        ax = fig.add_subplot(gs[0, j]); cs = cplot(ax, F[e]["run_logk_mean"], *lk, 16, cuts=0 if j == 0 else 2)
        ax.set_title(short[e])
        if j: ax.set_xticklabels([])
        if j: ax.set_yticklabels([])
        else: ax.set_ylabel("mean", fontsize=LAB)
        if j:
            ax2 = fig.add_subplot(gs[1, j]); cd = cplot(ax2, F[e]["run_logk_mean"] - g, *dl, 16, cuts=2)
            if j > 1: ax2.set_yticklabels([])
            if j == 1: ax2.set_ylabel("minus global", fontsize=LAB)
    cbar(fig, cs, fig.add_subplot(gs[0, 4]), r"mean $\log\kappa$")
    cbar(fig, cd, fig.add_subplot(gs[1, 4]), "difference")
    save(fig, out, "a10_smooth_means")
    # convergence bar chart (horizontal, so the sampler names stay readable)
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    conv = [P[e]["mpsrf"]["common"]["convergence_iteration"] / 1e3 for e, _, _ in SMOOTH]
    col = ["#555555" if k == "global" else "#00509b" for _, _, k in SMOOTH]
    y = np.arange(len(SMOOTH))[::-1]
    ax.barh(y, conv, color=col)
    for yi, v in zip(y, conv): ax.text(v + 1.5, yi, f"{v:.0f}k", va="center", fontsize=TICK)
    ax.set_yticks(y); ax.set_yticklabels([lab for _, lab, _ in SMOOTH], fontsize=TICK)
    ax.set_xlabel(r"iterations until MPSRF$<1.2$ ($\times10^3$)"); ax.set_xlim(0, max(conv) * 1.15)
    save(fig, out, "a10_smooth_conv")
    # posterior sd maps, shared colour bar
    sdshow = ["e0_global_all", "e3_proj_all", "e5_smooth_all", "e7_smooth_sub"]
    sdlab = {"e0_global_all": "Global,\nall at once", "e3_proj_all": "Projected,\nall at once",
             "e5_smooth_all": "Smoothed,\nall at once", "e7_smooth_sub": "Smoothed,\none subdomain"}
    sl = lim([F[e]["run_logk_sd"] for e in sdshow])
    fig = plt.figure(figsize=(7.4, 2.5))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.20)
    for j, e in enumerate(sdshow):
        ax = fig.add_subplot(gs[0, j]); cs = cplot(ax, F[e]["run_logk_sd"], *sl, 16, cuts=0 if j == 0 else 2)
        ax.set_title(sdlab[e], fontsize=TITLE)
        if j: ax.set_yticklabels([])
    cbar(fig, cs, fig.add_subplot(gs[0, 4]), r"sd of $\log\kappa$")
    save(fig, out, "a10_smooth_sd")
    # table
    band = smooth_band()
    gsd = F["e0_global_all"]["run_logk_sd"]
    lines = []
    for e, lab, _ in SMOOTH:
        p = P[e]; r = F[e]["run_logk_sd"] / gsd
        steps = p["step_final_median_per_group"]
        st = f"{steps[0]:.3f}" if len(steps) == 1 else f"{min(steps):.2f}--{max(steps):.2f}"
        acc = p["acceptance"]
        accs = f"{acc['mean']:.2f}" if acc["group_min"] == acc["group_max"] else f"{acc['mean']:.2f} ({acc['group_min']:.2f}--{acc['group_max']:.2f})"
        lines.append(f"{lab} & {accs} & {st} & {p['mpsrf']['common']['convergence_iteration'] / 1e3:.0f}k & "
                     f"{1e3 * p['relerr_post_M_median']:.1f} & {r.mean():.2f} / {r[band].mean():.2f} & "
                     f"{p['fields']['logk_mean_error_rms']:.2f} \\\\")
    with open(os.path.join(out, "a10_smooth_table.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO, "figures", "appendix"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    a7(a.out); a9(a.out); a10_grid(a.out); a10_smooth(a.out)
    print("wrote", sorted(os.listdir(a.out)))
