"""Figures and results table for the variance recovery study (paper, Section "Recovering variance").

Runs (64 chains each, runs/msm_local_kle_2026-11/<folder>/post/): global pCN, MSM projection (4 local modes),
whitened pseudo-inverse (3a), whitened + null-space term (3b), dual grid mixture (4b), dual grid alternating (6a).
The covariance-corrected MSM row comes from reports/msm_precision_correction/d4_64chains/summary.json
(moments only; no per-cell fields are stored, so it is a table row, not a map).

MPSRF: iterations to MPSRF < 1.2 in the full 64-dimensional state of each sampler: global theta for
pCN, 3b, 4b, 6a (theta has full rank there); the 64 local coefficients c for MSM and 3a (their theta lies in a
58-dimensional subspace, where the 64-dimensional MPSRF of theta is undefined). The 58-dimensional common-range
values are written alongside for the appendix.

Writes figures/msm_lov/{s1_mean_maps,s1_sd_maps,s1_band_bars}.{png,pdf} and tables/msm_lov/{results.json,results_table.tex}.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import msm_fieldplots as FP
import _common

R = os.path.join(_common.REPO, "runs", "msm_local_kle_2026-11")
CORR = os.path.join(_common.REPO, "reports", "msm_precision_correction", "d4_64chains", "summary.json")
FIG = os.path.join(_common.REPO, "figures", "msm_lov"); TAB = os.path.join(_common.REPO, "tables", "msm_lov")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.size": 11})
n = 32

# (key, map title, bar label, folder, MPSRF entry used for the 64-dim count)
RUNS = [("global", "Global pCN", "Global pCN", "exp1_global_s50", "theta"),
        ("msm", "MSM", "MSM", "exp2_primal_raw_s50", "c_local64"),
        ("w3a", "Whitened", "Whitened", "exp3a_primal_pinv_s50", "c_local64"),
        ("w3b", "Whitened and\naugmented", "Whitened and\naugmented", "exp3b_primal_aug_s50", "theta"),
        ("d4b", "Dual grid\nmixture", "Dual grid\nmixture", "exp4b_mixture_innovation", "theta"),
        ("d6a", "Dual grid\nalternating", "Dual grid\nalternating", "exp6a_alt_L1", "theta")]
CORR_FIELDS = os.path.join(_common.REPO, "reports", "msm_precision_correction", "d4_64chains", "fields_corrected.npz")

F, P, S = {}, {}, {}
for key, _, _, d, _ in RUNS:
    F[key] = np.load(os.path.join(R, d, "post", "fields.npz"))
    P[key] = json.load(open(os.path.join(R, d, "post", "post_summary.json")))
    S[key] = json.load(open(os.path.join(R, d, "summary.json")))
truth = F["global"]["logk_true"]
Z = np.load(CORR_FIELDS)
FC = dict(run_logk_mean=Z["logk_mean_corrected"], run_logk_sd=Z["logk_sd_corrected"])
SHOW = [(k, t, b, F[k]) for k, t, b, _, _ in RUNS] + [("corr", "Correction", "Correction", FC)]


def panels(items, fname, vmin, vmax, label, figsize, ncols=4):
    rows = int(np.ceil(len(items) / ncols))
    fig, axs = plt.subplots(rows, ncols, figsize=figsize, constrained_layout=True)
    axs = np.atleast_1d(axs).ravel()
    for a, (t, f) in zip(axs, items):
        cs = FP.contour(a, f, n, "jet", vmin, vmax)
        a.set_title(t, fontsize=11); a.set_xticks([]); a.set_yticks([])
    for a in axs[len(items):]:
        a.axis("off")
    cb = fig.colorbar(cs, ax=axs.tolist(), shrink=0.8, pad=0.02, label=label)
    cb.set_ticks(np.round(np.linspace(vmin, vmax, 6), 2))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{fname}.{ext}"), dpi=200)
    plt.close(fig)


# ---- maps ------------------------------------------------------------------------------
means = [("True field", truth)] + [(t, f["run_logk_mean"]) for k, t, _, f in SHOW]
m = max(abs(f).max() for _, f in means)
m = np.ceil(m * 4) / 4
panels(means, "s1_mean_maps", -m, m, r"$\log\kappa$", (10.0, 5.4))
sds = [(t, f["run_logk_sd"]) for k, t, _, f in SHOW]
panels(sds, "s1_sd_maps", 0.3, np.ceil(max(f.max() for _, f in sds) * 20) / 20, r"posterior sd of $\log\kappa$", (10.0, 5.4))

# ---- band bars (cells next to an interface vs block centres), as in the beamer figure ---
ix = np.repeat(np.arange(n), n); iy = np.tile(np.arange(n), n)
isadj = lambda i: ((i % 8 == 0) & (i > 0)) | ((i % 8 == 7) & (i < n - 1))
band = isadj(ix) | isadj(iy)
mid = (ix % 8 >= 3) & (ix % 8 <= 4) & (iy % 8 >= 3) & (iy % 8 <= 4)
g = F["global"]["run_logk_sd"]
bd = [f["run_logk_sd"][band].mean() / g[band].mean() for _, _, _, f in SHOW]
md = [f["run_logk_sd"][mid].mean() / g[mid].mean() for _, _, _, f in SHOW]
fig, ax = plt.subplots(figsize=(7.0, 3.0)); x = np.arange(len(SHOW))
ax.bar(x - .2, bd, .4, color="#00509b", label="next to interfaces")
ax.bar(x + .2, md, .4, color="#9ab8de", label="block centres")
ax.axhline(1, color="k", ls=":"); ax.set_xticks(x); ax.set_xticklabels([r[2] for r in SHOW], fontsize=8)
ax.set_ylabel("posterior sd / global sd"); ax.set_ylim(0.5, 1.12); ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"s1_band_bars.{ext}"), dpi=200)
plt.close(fig)

# ---- table -------------------------------------------------------------------------------
err_g = F["global"]["run_logk_mean"] - truth
rms = lambda e: float(np.sqrt(np.mean(e ** 2)))
rows = []
for (key, _, _, d, mp), b, c in zip(RUNS, bd, md):
    s = json.loads(S[key]["s_final_median"]) if isinstance(S[key]["s_final_median"], str) else S[key]["s_final_median"]
    acc = P[key]["acceptance"]
    acc = [v["mean"] for v in acc.values()] if isinstance(acc, dict) else [acc]
    sd = F[key]["run_logk_sd"]
    rows.append(dict(key=key, folder=d, step=[float(v) for v in s], acceptance=[float(v) for v in acc],
                     mpsrf64_entry=mp, mpsrf64_dim=P[key]["mpsrf"][mp]["dim"],
                     iters_mpsrf64=P[key]["mpsrf"][mp]["convergence_iteration"],
                     iters_mpsrf58=P[key]["mpsrf"].get("theta_range58_common", P[key]["mpsrf"].get("theta_range58"))["convergence_iteration"],
                     sd_ratio=float(np.mean(sd / g)), sd_ratio_interface=float(b), sd_ratio_centre=float(c),
                     logk_err_rms=rms(F[key]["run_logk_mean"] - truth),
                     logk_err_ratio=rms(F[key]["run_logk_mean"] - truth) / rms(err_g),
                     pressure_relerr=float(P[key]["relerr_post_M_median"])))
C = json.load(open(CORR)); Pc = C["pressure"]
sdc = FC["run_logk_sd"]
rows.append(dict(key="corr", source=CORR, sd_ratio=float(np.mean(sdc / g)), sd_ratio_interface=float(bd[-1]),
                 sd_ratio_centre=float(md[-1]), logk_err_rms=rms(FC["run_logk_mean"] - truth),
                 logk_err_ratio=rms(FC["run_logk_mean"] - truth) / rms(err_g),
                 pressure_relerr=Pc["corrected_gaussian"]["relerr_median"],
                 pressure_check=dict(msm_chain_states=Pc["msm_chain_states"]["relerr_median"],
                                     msm_gaussian=Pc["msm_gaussian"]["relerr_median"]),
                 note="covariance correction of the first-pass MSM chains (4 local modes, burn 50k); iterations, step "
                      "size and acceptance are those of MSM; pressure RE from 1,000 draws of the corrected Gaussian"))
json.dump(dict(rows=rows, interface_band="cells adjacent to an interface", centre_band="2x2 central cells of each block",
               mpsrf_note=__doc__.split("MPSRF:")[1].split("Writes")[0].strip()),
          open(os.path.join(TAB, "results.json"), "w"), indent=1)

names = dict(global_="Global pCN", msm="MSM", w3a="Whitened", w3b="Whitened and augmented",
             d4b="Dual grid mixture", d6a="Dual grid alternating", corr="Correction")
fmt_s = lambda v: "/".join(f"{x:.3f}" for x in v)
fmt_a = lambda v: "/".join(f"{x:.2f}" for x in v)
lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r"Sampler & step $s$ & acc. & it.\ to MPSRF$<1.2$ & sd ratio & $\log\kappa$ error / pCN & pressure RE \\",
         r"\midrule"]
for r in rows:
    nm = names["global_" if r["key"] == "global" else r["key"]]
    if r["key"] == "corr":
        lines.append(f"{nm} & \\multicolumn{{3}}{{c}}{{as MSM}} & {r['sd_ratio']:.2f} ({r['sd_ratio_interface']:.2f}) & "
                     f"{r['logk_err_ratio']:.2f} & -- \\\\")
        continue
    lines.append(f"{nm} & {fmt_s(r['step'])} & {fmt_a(r['acceptance'])} & {r['iters_mpsrf64']/1e3:.1f}k & "
                 f"{r['sd_ratio']:.2f} ({r['sd_ratio_interface']:.2f}) & {r['logk_err_ratio']:.2f} & {r['pressure_relerr']:.4f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "results_table.tex"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# ---- appendix table: correction in the context of pCN and MSM with 4 and 6 local modes -------------
# sd ratios and mean differences of the MSM rows come from the correction summaries (the same chains the
# correction was applied to: first-pass runs, burn 50k, reference exp1_global), so each corrected row sits
# next to its own uncorrected row.
pg = json.load(open(os.path.join(R, "exp1_global_s50", "post", "post_summary.json")))
app = [dict(name="Global pCN", modes="--", rank="64", mp=pg["mpsrf"]["theta"], sd=(1, 1, 1), md=0.0)]
for modes, folder, entry, cdir in [(4, "exp2_primal_raw_s50", "c_local64", "d4_64chains"),
                                   (6, "exp2_6_primal_raw_d6", "c_local96", "d6_64chains")]:
    pp = json.load(open(os.path.join(R, folder, "post", "post_summary.json")))
    cs = json.load(open(os.path.join(_common.REPO, "reports", "msm_precision_correction", cdir, "summary.json")))
    for tag, k in (("", "msm_uncorrected"), (" + correction", "corrected")):
        u = cs[k]
        app.append(dict(name=(f"Correction, {modes} local modes" if tag else f"MSM, {modes} local modes"), modes=str(modes * 16), rank=str(cs["r_plus"]),
                        mp=pp["mpsrf"][entry] if not tag else None,
                        sd=(u["sd_ratio_mean"], u["sd_ratio_interface"], u["sd_ratio_interior"]),
                        md=u["mean_rms_diff_over_sd"]))
L = [r"\begin{tabular}{lcccccc}", r"\toprule",
     r"Sampler & $p$ & $\operatorname{rank}B_p$ & it.\ to MPSRF$<1.2$ (dim.) & sd ratio: all / interfaces / interior & mean diff.\ (global sd) \\",
     r"\midrule"]
for a in app:
    it = "as above" if a["mp"] is None else f"{a['mp']['convergence_iteration']/1e3:.1f}k ({a['mp']['dim']})"
    L.append(f"{a['name']} & {a['modes']} & {a['rank']} & {it} & "
             f"{a['sd'][0]:.2f} / {a['sd'][1]:.2f} / {a['sd'][2]:.2f} & {a['md']:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(TAB, "appendix_correction_table.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
