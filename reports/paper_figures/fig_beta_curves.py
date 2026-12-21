"""The four representations of beta_bar(rho) for the tracer problem (paper Figures 8 and 9).

  fig_beta_overlay.pdf   median fitted curve of each model overlaid, with the simulations' mean (markers),
                         central 90% interval (dashed) and the 3D LLM curve
                         K* exp(-sigma_G^2 rho^2 / 6) (grey dash-dot)                     (fig:beta-overlay)
  fig_beta_models.pdf    2x2, one panel per model (degree 2, 4, 6, PCHIP) on shared axes: every realization
                         (grey), their 90% interval, the median fit and its 90% bootstrap band; one legend
                                                                                           (fig:beta-models)

Same computation as experiments/plot_beta_curves.py (bootstrap_fits, seed 0, 2000 resamples), restyled.

Data (in the repo): runs/juno_external_2026-10/results/e3_external/curve_external.npz

    python reports/paper_figures/fig_beta_curves.py      -> paper_figures/fig_beta_{overlay,models}.pdf
"""
import argparse
import os

import numpy as np

import paper_style as S
import matplotlib.pyplot as plt
from brho.curvefit import bootstrap_fits

SLOTS = {"poly2": "#2a78d6", "poly4": "#eb6834", "poly6": "#1baf7a", "pchip": "#eda100"}
DASH = {"poly2": "-", "poly4": (0, (5, 2)), "poly6": (0, (1.2, 1.4)), "pchip": (0, (5, 1.6, 1.2, 1.6))}
LABEL = {"poly2": "degree 2", "poly4": "degree 4", "poly6": "degree 6", "pchip": "PCHIP"}
YLAB = r"$\bar\beta(\rho)$  [$10^{-13}$ m$^2$]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curve", default=os.path.join(S.REPO, "runs", "juno_external_2026-10", "results",
                                                    "e3_external", "curve_external.npz"))
    ap.add_argument("--Kexp", type=float, default=1.036016e-13)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--field-var", type=float, default=0.935,
                    help="pointwise variance sigma_G^2 of the KLE-truncated prior field (LLM exponent uses sigma_G^2 rho^2)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    z = np.load(S.need(a.curve, "written by experiments/run_external_curve.py on the cluster"))
    rhos, keff, K0 = z["rhos"], z["keff"], float(z["K0"])
    boot = bootstrap_fits(rhos, keff, K0, [2, 4, 6], a.n_boot, a.seed, True, 0.90)
    U = 1e-13
    beta_i = a.Kexp * K0 / keff / U
    d_lo, d_hi = np.percentile(beta_i, [5, 95], axis=1)
    mean_beta = a.Kexp * np.exp(-np.log(keff / K0).mean(1)) / U
    g = boot["grid"]
    fit = {nm: tuple(a.Kexp * np.exp(-v) / U for v in (boot[nm]["median"], boot[nm]["hi"], boot[nm]["lo"]))
           for nm in boot["names"]}

    # ---- overlay
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    ax.plot(rhos, d_lo, color="0.35", lw=1.0, ls=(0, (4, 2.5)), label="90% interval of simulations")
    ax.plot(rhos, d_hi, color="0.35", lw=1.0, ls=(0, (4, 2.5)))
    for nm in boot["names"]:
        ax.plot(g, fit[nm][0], color=SLOTS[nm], ls=DASH[nm], lw=2.0, label=LABEL[nm])
    llm = a.Kexp * np.exp(-(0.5 - 1.0 / 3.0) * a.field_var * g ** 2) / U
    ax.plot(g, llm, color="0.45", lw=1.4, ls=(0, (6, 2, 1.5, 2)), label=r"LLM, $D=3$")
    ax.plot(rhos, mean_beta, "o", ms=3, mfc="k", mec="w", mew=0.5, ls="none", zorder=5,
            label="mean of simulations")
    ax.set_yscale("log"); ax.set_xlabel(r"$\rho$"); ax.set_ylabel(YLAB)
    S.grid(ax)
    S.boxed_legend(ax, loc="upper left")
    fig.tight_layout(pad=0.3)
    S.save(fig, "fig_beta_overlay", a.out)

    # ---- one panel per model, shared axes, one legend
    rng = np.random.default_rng(a.seed)
    dr = float(np.median(np.diff(rhos)))
    n = beta_i.shape[1]
    xs = np.repeat(rhos, n) + rng.uniform(-0.38 * dr, 0.38 * dr, size=beta_i.size)
    fig, axs = plt.subplots(2, 2, figsize=(5.6, 4.0), sharex=True, sharey=True)
    for ax, nm in zip(axs.ravel(), boot["names"]):
        ax.scatter(xs, beta_i.ravel(), s=0.8, color="#9a9992", alpha=0.15, lw=0, rasterized=True,
                   label="simulations")
        ax.plot(rhos, d_lo, color="0.3", lw=0.9, ls=(0, (4, 2.5)), label="90% interval of simulations")
        ax.plot(rhos, d_hi, color="0.3", lw=0.9, ls=(0, (4, 2.5)))
        med, lo, hi = fit[nm]
        ax.fill_between(g, lo, hi, color=SLOTS[nm], alpha=0.35, lw=0, label="90% interval of fit")
        ax.plot(g, med, color=SLOTS[nm], lw=1.8, label="median of fit")
        ax.set_yscale("log")
        ax.text(0.04, 0.95, LABEL[nm], transform=ax.transAxes, va="top", fontsize=9.5,
                bbox=dict(fc="w", ec="none", pad=1))
        S.grid(ax)
    for ax in axs[1]:
        ax.set_xlabel(r"$\rho$")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\bar\beta$  [$10^{-13}$ m$^2$]")
    h, l = axs[0, 0].get_legend_handles_labels()
    order = [l.index(k) for k in ("simulations", "90% interval of simulations", "median of fit")]
    import matplotlib.lines as mlines
    hs = [mlines.Line2D([], [], marker="o", ms=3, color="#9a9992", ls="none"), h[order[1]],
          mlines.Line2D([], [], color="0.2", lw=1.8)]
    S.boxed_legend(axs[0, 0], hs, ["simulations", "90% interval of simulations", "median fit (colour)"],
                   loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=7.5)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.4)
    S.save(fig, "fig_beta_models", a.out)


if __name__ == "__main__":
    main()
