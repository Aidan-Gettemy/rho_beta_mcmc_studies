"""Paper figures and tables for Example 2 (runs/ex2_msm_2026-12*, three likelihood widths).

Body (Section 4.1), from the study with the likelihood twice as wide (sigma_R = 2 eps, --lik-scale 0.25):
  fig_ex2_fields      reference log-permeability and the posterior mean of log kappa of the all-at-once samplers
                      (global pCN, MSM 2x2, MSM 4x4); one colour scale.
  ex2_table_body.tex  ten arms: frozen step size beta, acceptance rate (target), iterations until the MPSRF stays below
                      1.2, relative error after burn-in (median [5%, 95%]).
Appendix (all three widths sigma_R = eps, 2 eps, 4 eps):
  ex2_table_iters.tex      iterations until the MPSRF stays below 1.2 for every arm and width
  ex2_table_speedup.tex    global / MSM iterations for matched updates
  ex2_table_accuracy.tex   MSM all at once against global pCN all at once: sd ratio, mean difference, relative error
  fig_ex2_speedup          the speed-ups against the likelihood width
  fig_ex2_relerr_median    median relative error over the 64 chains against iteration, all arms, one panel per width

MPSRF: on the 64-dimensional native state of each arm (theta for the global arms, the 64 local coefficients c for MSM),
window from iteration 0; "stays below 1.2" = the iteration after which it never rises above 1.2 again.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import _common

ROOTS = {"1": "ex2_msm_2026-12", "1/4": "ex2_msm_2026-12_p0_25", "1/16": "ex2_msm_2026-12_p0_0625"}
WIDTH = {"1": r"\epsilon", "1/4": r"2\epsilon", "1/16": r"4\epsilon"}
BODY = "1/4"
# (arm, family, update) in table order
ARMS = [("ga", "Global pCN", "all at once"), ("gb16", "Global pCN", "blocks of 16"),
        ("gb4", "Global pCN", "blocks of 4"), ("g1", "Global pCN", "one coefficient"),
        ("m2_a", r"MSM $2\times2$", "all at once"), ("m2_s", r"MSM $2\times2$", "one subdomain (16)"),
        ("m2_1", r"MSM $2\times2$", "one coefficient"),
        ("m4_a", r"MSM $4\times4$", "all at once"), ("m4_s", r"MSM $4\times4$", "one subdomain (4)"),
        ("m4_1", r"MSM $4\times4$", "one coefficient")]
PAIRS = [("gb4", "m4_s", r"4 at a time: $4\times4$ subdomain vs global blocks of 4"),
         ("gb16", "m2_s", r"16 at a time: $2\times2$ subdomain vs global blocks of 16"),
         ("ga", "m4_a", r"all at once, MSM $4\times4$"), ("ga", "m2_a", r"all at once, MSM $2\times2$"),
         ("g1", "m4_1", r"one coefficient, MSM $4\times4$"), ("g1", "m2_1", r"one coefficient, MSM $2\times2$")]
OUT = os.path.join(_common.REPO, "figures", "ex2")
n = 32
xg = np.r_[0.0, (np.arange(n) + 0.5) / n, 1.0]
plain = lambda s: s.replace(r"$2\times2$", "2x2").replace(r"$4\times4$", "4x4")


def load(k, a):
    d = os.path.join(_common.REPO, "runs", ROOTS[k], a, "post")
    s = json.load(open(os.path.join(d, "post_summary.json")))
    m = s["mpsrf"]["native"]
    return dict(stay=m["stays_below_from_iteration"], final=m["mpsrf_final"], n=s["n_iter"], beta=s["beta"],
                ar=s["acceptance"]["mean"], target=s["target_ar"], rel=s["relerr_tail"],
                f=np.load(os.path.join(d, "fields.npz")), c=np.load(os.path.join(d, "curves.npz")))


D = {(k, a): load(k, a) for k in ROOTS for a, _, _ in ARMS}
kit = lambda v: f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.0f}k"
iters = lambda r: kit(r["stay"]) if r["stay"] else rf"$>${kit(r['n'])} ({r['final']:.2f})"
wcol = lambda k: rf"$\sigma_R={WIDTH[k]}$"


def cplot(ax, f, lim):
    F = np.pad(np.asarray(f).reshape(n, n), 1, mode="edge")          # F[ix, iy], edge rows repeated to the boundary
    cs = ax.contourf(xg, xg, F.T, levels=np.linspace(-lim, lim, 25), cmap="jet", extend="both")
    ax.set_aspect("equal"); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=8)
    return cs


def fields_figure():
    f = {a: D[BODY, a]["f"] for a in ("ga", "m2_a", "m4_a")}
    panels = [("Reference", f["ga"]["logk_true"]), ("Global pCN", f["ga"]["post_logk_mean"]),
              (r"MSM $2\times2$", f["m2_a"]["post_logk_mean"]), (r"MSM $4\times4$", f["m4_a"]["post_logk_mean"])]
    lim = float(np.ceil(max(abs(p[1]).max() for p in panels) * 4) / 4)
    fig = plt.figure(figsize=(12.4, 3.2))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.05], wspace=0.08)
    for j, (t, v) in enumerate(panels):
        ax = fig.add_subplot(gs[0, j]); cs = cplot(ax, v, lim); ax.set_title(t, fontsize=11)
        ax.set_xticklabels(["0" if j == 0 else "", "0.5", "1"])
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_yticklabels(["0", "0.5", "1"])
    cb = fig.colorbar(cs, cax=fig.add_subplot(gs[0, 4]), label=r"$\log\kappa$")
    cb.set_ticks(np.arange(-np.floor(lim), np.floor(lim) + 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_ex2_fields.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def body_table():
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Sampler & update & $\beta$ & acceptance (target) & iterations to MPSRF $<1.2$ & relative error ($\times10^{-3}$) \\",
         r"\midrule"]
    prev = None
    for a, fam, upd in ARMS:
        r = D[BODY, a]; q = r["rel"]
        if prev and fam != prev:
            L.append(r"\midrule")
        L.append(f"{fam if fam != prev else ''} & {upd} & {r['beta']:.4f} & {100*r['ar']:.1f}\\% ({100*r['target']:.0f}\\%) & "
                 f"{iters(r)} & {1e3*q['median']:.2f} [{1e3*q['q05']:.2f}, {1e3*q['q95']:.2f}] \\\\")
        prev = fam
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "ex2_table_body.tex"), "w").write("\n".join(L) + "\n")


def appendix_tables():
    ks = list(ROOTS)
    L = [r"\begin{tabular}{ll" + "c" * len(ks) + "}", r"\toprule",
         "Sampler & update & " + " & ".join(wcol(k) for k in ks) + r" \\", r"\midrule"]
    prev = None
    for a, fam, upd in ARMS:
        if prev and fam != prev:
            L.append(r"\midrule")
        L.append(f"{fam if fam != prev else ''} & {upd} & " + " & ".join(iters(D[k, a]) for k in ks) + r" \\")
        prev = fam
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "ex2_table_iters.tex"), "w").write("\n".join(L) + "\n")

    sp = {}
    L = [r"\begin{tabular}{l" + "c" * len(ks) + "}", r"\toprule",
         "Matched updates (global / MSM iterations) & " + " & ".join(wcol(k) for k in ks) + r" \\", r"\midrule"]
    for g, m, lab in PAIRS:
        cells = []
        for k in ks:
            G, M = D[k, g], D[k, m]
            if G["stay"] and M["stay"]:
                v, b = G["stay"] / M["stay"], ""
            elif M["stay"]:                       # global not converged by its run length: lower bound
                v, b = G["n"] / M["stay"], ">="
            elif G["stay"]:                       # MSM not converged: upper bound
                v, b = G["stay"] / M["n"], "<="
            else:
                cells.append("--"); continue
            sp[g, m, k] = (v, b)
            cells.append({"": "", ">=": r"$\geq$", "<=": r"$\leq$"}[b] + f"{v:.2f}")
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "ex2_table_speedup.tex"), "w").write("\n".join(L) + "\n")

    acc = {}
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r"$\sigma_R$ & sampler (all at once) & sd ratio & mean difference (global sd) & relative error ($\times10^{-3}$) \\",
         r"\midrule"]
    for k in ks:
        g = D[k, "ga"]
        L.append(rf"${WIDTH[k]}$ & Global pCN & 1 & 0 & {1e3*g['rel']['median']:.2f} \\")
        for a, lab in (("m2_a", r"MSM $2\times2$"), ("m4_a", r"MSM $4\times4$")):
            z = D[k, a]
            sdr = float(np.mean(z["f"]["post_logk_sd"] / g["f"]["post_logk_sd"]))
            md = float(np.sqrt(np.mean((z["f"]["post_logk_mean"] - g["f"]["post_logk_mean"]) ** 2))
                       / g["f"]["post_logk_sd"].mean())
            ex = z["rel"]["median"] / g["rel"]["median"] - 1
            acc[k, a] = dict(sd_ratio=sdr, mean_diff=md, relerr_excess=ex)
            L.append(rf" & {lab} & {sdr:.2f} & {md:.2f} & {1e3*z['rel']['median']:.2f} ({100*ex:+.1f}\%) \\")
        if k != ks[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "ex2_table_accuracy.tex"), "w").write("\n".join(L) + "\n")
    return sp, acc


def speedup_figure(sp):
    ks = list(ROOTS); x = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    sty = {("gb4", "m4_s"): ("C3", "o", "-"), ("gb16", "m2_s"): ("C1", "s", "-"),
           ("ga", "m4_a"): ("C0", "o", "--"), ("ga", "m2_a"): ("C2", "s", "--"),
           ("g1", "m4_1"): ("C4", "o", ":"), ("g1", "m2_1"): ("C5", "s", ":")}
    for g, m, lab in PAIRS:
        c, mk, ls = sty[g, m]
        ax.plot(x, [sp.get((g, m, k), (np.nan, ""))[0] for k in ks], color=c, marker=mk, ls=ls, label=plain(lab))
        for xi, k in zip(x, ks):
            v, b = sp.get((g, m, k), (None, ""))
            if b:
                ax.annotate("≥" if b == ">=" else "≤", (xi, v), textcoords="offset points", xytext=(6, -4),
                            fontsize=10, color=c)
    ax.axhline(1, color="k", lw=0.7)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([rf"$\sigma_R={WIDTH[k]}$" for k in ks])
    ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"]); ax.set_ylim(0.4, 10)
    ax.set_ylabel("global / MSM iterations to MPSRF < 1.2")
    ax.set_xlabel("likelihood width (data less informative →)")
    ax.legend(fontsize=7.2, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_ex2_speedup.{ext}"), dpi=200)
    plt.close(fig)


def relerr_figure():
    ks = list(ROOTS)
    fig, axs = plt.subplots(1, len(ks), figsize=(13.5, 4.0), constrained_layout=True)
    col = {"ga": "k", "gb16": "0.35", "gb4": "0.6", "g1": "0.2", "m2_a": "C0", "m2_s": "C9", "m2_1": "C2",
           "m4_a": "C3", "m4_s": "C1", "m4_1": "C6"}
    lsty = {"ga": "-", "gb16": "--", "gb4": ":", "g1": "-."}
    for ax, k in zip(axs, ks):
        for a, fam, upd in ARMS:
            c = D[k, a]["c"]
            ax.plot(c["relerr_median_its"], c["relerr_median"], color=col[a], ls=lsty.get(a, "-"), lw=1.1,
                    label=f"{plain(fam)}, {upd}")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(rf"$\sigma_R={WIDTH[k]}$")
        ax.set_xlabel("iteration (forward solves)")
    axs[0].set_ylabel("relative error, median over 64 chains")
    axs[-1].legend(fontsize=6.5, loc="upper right")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"fig_ex2_relerr_median.{ext}"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fields_figure(); body_table()
    sp, acc = appendix_tables(); speedup_figure(sp); relerr_figure()
    json.dump(dict(iterations={f"{k}|{a}": D[k, a]["stay"] for k in ROOTS for a, _, _ in ARMS},
                   speedup={f"{g}/{m}|{k}": v for (g, m, k), v in sp.items()},
                   accuracy={f"{a}|{k}": v for (k, a), v in acc.items()}),
              open(os.path.join(OUT, "ex2_numbers.json"), "w"), indent=1)
    for f in ("ex2_table_body.tex", "ex2_table_iters.tex", "ex2_table_speedup.tex", "ex2_table_accuracy.tex"):
        print(open(os.path.join(OUT, f)).read())
