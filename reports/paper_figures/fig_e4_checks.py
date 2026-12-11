"""Curve-sampler posterior checks (paper Figures 5 and 6), no panel titles (numbers go in the captions).

  fig_ppc.pdf          (fig:e4_ppc)  posterior-predicted pressure (mean, 90% bar) against observed with y = x;
                       scaled residuals against N(0, 1); predicted K_eff with K* and the true K_eff
  fig_posteriors.pdf   (fig:e4_posteriors)  rho with its prior, beta = beta_bar(rho), level (mean of log kappa);
                       90% intervals shaded, truths as red lines, one legend

Data: paper_figures/data/e4_ppc.npz, e4_posteriors.npz -- written on the cluster by extract_cluster.py
(the chains are not in the repo). The script prints the numbers the captions quote.

    python reports/paper_figures/fig_e4_checks.py        -> paper_figures/fig_{ppc,posteriors}.pdf
"""
import argparse
import os

import numpy as np
from scipy import stats

import paper_style as S
import matplotlib.pyplot as plt
from brho.beta_upgrade import summarize

HOW = "run reports/paper_figures/extract_cluster.py on the cluster and commit paper_figures/data/"
SIZE = (S.FULL, 2.2)


def lognormal_pdf(x, mu, s):
    return np.exp(-0.5 * ((np.log(x) - mu) / s) ** 2) / (x * s * np.sqrt(2 * np.pi))


def ppc(data, out):
    z = np.load(S.need(os.path.join(data, "e4_ppc.npz"), HOW))
    d, pm, lo, hi, sp = z["d_p"], z["p_mean"], z["p_lo"], z["p_hi"], float(z["sigma_p"])
    fig, ax = plt.subplots(1, 3, figsize=SIZE)
    ax[0].errorbar(d, pm, yerr=[pm - lo, hi - pm], fmt=".", ms=2.5, color=S.C_CURVE, ecolor=S.C_CURVE,
                   elinewidth=0.5, alpha=0.8)
    a, b = d.min(), d.max()
    ax[0].plot([a, b], [a, b], "k-", lw=0.8)
    ax[0].set_xlabel("observed pressure"); ax[0].set_ylabel("predicted pressure")
    res = (d - pm) / sp
    ax[1].hist(res, 25, density=True, color=S.C_BAND, edgecolor="w", lw=0.4)
    x = np.linspace(-4, 4, 200)
    ax[1].plot(x, stats.norm.pdf(x), "k--", lw=1.0)
    ax[1].set_xlabel("scaled residual"); ax[1].set_ylabel("density")
    ax[2].hist(z["keff"], 40, density=True, color="#7fd0a8", edgecolor="w", lw=0.4)
    ax[2].axvline(float(z["keff_obs"]), color="r", lw=1.6, label=r"$K^*$ (measured)")
    ax[2].axvline(float(z["keff_true"]), color="k", ls=":", lw=1.4, label=r"$K_{\mathrm{eff}}$ of the truth")
    ax[2].set_xlabel(r"predicted $K_{\mathrm{eff}}$"); ax[2].set_ylabel("density")
    ax[2].xaxis.set_major_locator(plt.MaxNLocator(4))
    S.boxed_legend(ax[2], loc="upper right", fontsize=7.5)
    for a_ in ax:
        S.grid(a_)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    S.save(fig, "fig_ppc", out)
    print(f"caption: scaled residuals mean {res.mean():.2f}, sd {res.std():.2f}")


def posteriors(data, out):
    z = np.load(S.need(os.path.join(data, "e4_posteriors.npz"), HOW))
    rho, beta, lev = z["rho"], z["beta"], z["level"]
    fig, ax = plt.subplots(1, 3, figsize=SIZE)
    q = {}
    for a_, x, tr, col, lab in ((ax[0], rho, float(z["rho_true"]), S.C_BAND, r"$\rho$"),
                                (ax[1], beta, float(z["beta_true"]), "#7fd0a8", r"$\beta=\bar\beta(\rho)$"),
                                (ax[2], lev, float(z["level_true"]), "#b07fd0",
                                 r"level (spatial mean of $\log\kappa$)")):
        s = summarize(x, tr)
        q[lab] = s
        a_.hist(x, 40, density=True, color=col, edgecolor="w", lw=0.4, label="posterior")
        a_.axvspan(s["lo"], s["hi"], color="k", alpha=0.07, lw=0, label="90% interval")
        a_.axvline(tr, color="r", lw=1.6, label="truth")
        a_.set_xlabel(lab)
        a_.xaxis.set_major_locator(plt.MaxNLocator(5))
        S.grid(a_)
    xx = np.linspace(max(0.05, rho.min() * 0.5), min(float(z["rho_max"]), rho.max() * 1.8), 300)
    ax[0].plot(xx, lognormal_pdf(xx, float(z["mu_rho"]), float(z["s_rho"])), "--", color="0.35", lw=1.0,
               label="prior")
    ax[0].set_ylabel("density")
    h, l = ax[0].get_legend_handles_labels()
    order = [l.index(k) for k in ("posterior", "prior", "90% interval", "truth")]
    S.boxed_legend(ax[0], [h[i] for i in order], [l[i] for i in order], loc="upper right", fontsize=7.5)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    S.save(fig, "fig_posteriors", out)
    for k, s in q.items():
        print(f"caption: {k}: median {s['median']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=S.DATA)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ppc(a.data, a.out)
    posteriors(a.data, a.out)


if __name__ == "__main__":
    main()
