"""Paper figures and table for the Example-2 study (runs/ex2_msm_2026-12).

fig_ex2_fields: top row the reference log-permeability; second row the posterior mean of log kappa for global pCN
(all at once, ga), MSM 2x2 all at once (m2_a) and MSM 4x4 all at once (m4_a); third row their posterior sd. Each row
uses the colour limits of global pCN (the reference shares the mean row's limits), one colour bar per row on the right;
values outside the limits are clipped and marked by the arrow ends of the colour bar.

fig_ex2_relerr (--traces FILE): relative error against iteration for every arm: the 2.5-97.5% band over the 64 chains
at each iteration and one randomly chosen chain. Needs relerr_traces.npz from experiments/ex2_extract_relerr.py
(the per-iteration relative errors stay with the chains on the cluster).

Table: frozen step size, acceptance rate, iterations until the MPSRF stays below 1.2 (64-dimensional native state:
theta for the global arms, local coefficients c for MSM), relative error after burn-in (median [5%, 95%]).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import _common

R = os.path.join(_common.REPO, "runs", "ex2_msm_2026-12")
ARMS = [("ga", "Global pCN, all at once"), ("g1", "Global pCN, one coefficient"),
        ("m2_a", "MSM 2x2, all at once"), ("m2_s", "MSM 2x2, one subdomain"), ("m2_1", "MSM 2x2, one coefficient"),
        ("m4_a", "MSM 4x4, all at once"), ("m4_s", "MSM 4x4, one subdomain"), ("m4_1", "MSM 4x4, one coefficient")]
n = 32
x = np.r_[0.0, (np.arange(n) + 0.5) / n, 1.0]          # cell centres plus the two boundaries (edge values repeated)


def cplot(ax, f, vmin, vmax, levels=21):
    F = np.pad(np.asarray(f).reshape(n, n), 1, mode="edge")   # F[ix, iy]
    cs = ax.contourf(x, x, F.T, levels=np.linspace(vmin, vmax, levels), cmap="jet", extend="both")
    ax.set_aspect("equal"); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.tick_params(labelsize=8)
    return cs


def fields_figure(out):
    Z = {a: np.load(os.path.join(R, a, "post", "fields.npz")) for a in ("ga", "m2_a", "m4_a")}
    truth = Z["ga"]["logk_true"]
    mlo, mhi = Z["ga"]["post_logk_mean"].min(), Z["ga"]["post_logk_mean"].max()
    slo, shi = Z["ga"]["post_logk_sd"].min(), Z["ga"]["post_logk_sd"].max()
    titles = {"ga": "Global pCN", "m2_a": r"MSM $2\times2$", "m4_a": r"MSM $4\times4$"}
    fig = plt.figure(figsize=(9.4, 9.2))
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1, 0.06], wspace=0.12, hspace=0.28)
    ax = fig.add_subplot(gs[0, 1]); cplot(ax, truth, mlo, mhi); ax.set_title("Reference", fontsize=11)
    for j, a in enumerate(("ga", "m2_a", "m4_a")):
        ax = fig.add_subplot(gs[1, j]); csm = cplot(ax, Z[a]["post_logk_mean"], mlo, mhi)
        ax.set_title(f"{titles[a]}: mean", fontsize=11)
        ax = fig.add_subplot(gs[2, j]); css = cplot(ax, Z[a]["post_logk_sd"], slo, shi)
        ax.set_title(f"{titles[a]}: sd", fontsize=11)
    for row, cs, lab in ((1, csm, r"$\log\kappa$"), (2, css, r"sd of $\log\kappa$")):
        cb = fig.colorbar(cs, cax=fig.add_subplot(gs[row, 3]), label=lab)
        cb.set_ticks(np.round(np.linspace(cs.levels[0], cs.levels[-1], 5), 2))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_ex2_fields.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def relerr_figure(out, traces, note=None):
    T = np.load(traces)
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.6), sharey=True, constrained_layout=True)
    for ax, (a, lab) in zip(axs.ravel(), ARMS):
        it, lo, hi, one = T[f"{a}_its"], T[f"{a}_q025"], T[f"{a}_q975"], T[f"{a}_chain"]
        ax.fill_between(it, lo, hi, color="#9ab8de", lw=0, label="95% band over chains")
        ax.plot(T[f"{a}_chain_its"], one, color="#00509b", lw=0.6, label=f"chain {int(T[a + '_chain_id'])}")
        ax.axhline(float(T["eps"]), color="r", ls="--", lw=0.8, label=r"noise level $\epsilon$")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(lab, fontsize=10)
        ax.set_xlim(1, it[-1])
    for ax in axs[1]: ax.set_xlabel("iteration (forward solves)")
    for ax in axs[:, 0]: ax.set_ylabel("relative error")
    axs[0, 0].legend(fontsize=7, loc="upper right")
    if note: fig.suptitle(note, fontsize=10, color="0.4")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_ex2_relerr.{ext}"), dpi=200)
    plt.close(fig)


def table(out):
    rows = []
    for a, lab in ARMS:
        s = json.load(open(os.path.join(R, a, "post", "post_summary.json")))
        m = s["mpsrf"]["native"]; r = s["relerr_tail"]
        rows.append(dict(arm=a, label=lab, beta=s["beta"], target=s["target_ar"], ar=s["acceptance"]["mean"],
                         n_iter=s["n_iter"], mpsrf_final=m["mpsrf_final"], first_below=m["first_below_iteration"],
                         stays_below=m["stays_below_from_iteration"], relerr_median=r["median"], relerr_q05=r["q05"],
                         relerr_q95=r["q95"], range=s["mpsrf"].get("range")))
    json.dump(rows, open(os.path.join(out, "ex2_table.json"), "w"), indent=1)
    k = lambda v: "--" if v is None else (f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.0f}k")
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Method & update & step $\beta$ & acc.\ (target) & it.\ to MPSRF$<1.2$ & relative error, median [5\%, 95\%] \\",
         r"\midrule"]
    for r in rows:
        meth, upd = r["label"].split(", ")
        mp = k(r["stays_below"]) if r["stays_below"] else f"not by {k(r['n_iter'])} ({r['mpsrf_final']:.2f})"
        L.append(f"{meth.replace('2x2', '$2\\times2$').replace('4x4', '$4\\times4$')} & {upd} & {r['beta']:.4f} & "
                 f"{100*r['ar']:.1f}\\% ({100*r['target']:.0f}\\%) & {mp} & "
                 f"{1e3*r['relerr_median']:.2f} [{1e3*r['relerr_q05']:.2f}, {1e3*r['relerr_q95']:.2f}]$\\times10^{{-3}}$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "ex2_table.tex"), "w").write("\n".join(L) + "\n")
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default=None)
    ap.add_argument("--traces-note", default=None)
    ap.add_argument("--out", default=os.path.join(_common.REPO, "figures", "ex2"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fields_figure(a.out)
    print("\n".join(table(a.out)))
    if a.traces:
        relerr_figure(a.out, a.traces, a.traces_note)
