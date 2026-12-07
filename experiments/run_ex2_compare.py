"""
Comparison of the arms of the Example-2 MSM study, from each arm's post/ folder (experiments/run_ex2_post.py).
Writes <root>/compare/:
    mpsrf_all.png       MPSRF against forward solves per chain, every arm (MSM arms: range coordinates V_+^T theta;
                        global arms: theta); dashed: the native MSM state c
    relerr_all.png      tail posterior densities of the relative error, every arm, with eps
    fields_all.png      posterior mean / sd of log kappa and of the pressure, one row per arm (shared color scale per
                        column), truth in the first row
    summary.md, summary.csv  one row per arm

    python experiments/run_ex2_compare.py --root runs/ex2_msm_2026-12
"""
import _common  # noqa: F401
import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from brho import msmex2 as X  # noqa: E402
import msm_fieldplots as FP  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--arms", nargs="*", default=list(X.ARMS))
    a = ap.parse_args(argv)
    arms = [k for k in a.arms if os.path.exists(os.path.join(a.root, k, "post", "post_summary.json"))]
    if not arms:
        raise SystemExit("no post-processed arms found")
    out = os.path.join(a.root, "compare"); os.makedirs(out, exist_ok=True)
    P = {k: json.load(open(os.path.join(a.root, k, "post", "post_summary.json"))) for k in arms}
    C = {k: dict(np.load(os.path.join(a.root, k, "post", "curves.npz"))) for k in arms}
    F = {k: dict(np.load(os.path.join(a.root, k, "post", "fields.npz"))) for k in arms}

    # MPSRF
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, k in enumerate(arms):
        key = "range" if "range_its" in C[k] else "native"
        ax.plot(C[k][f"{key}_its"], C[k][f"{key}_mpsrf"], color=f"C{i}", label=f"{k}: {X.ARMS[k]['label']}")
        if key == "range":
            ax.plot(C[k]["native_its"], C[k]["native_mpsrf"], color=f"C{i}", ls="--", lw=.8)
    ax.axhline(1.2, color="0.5", ls=":")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("iteration (forward solves per chain)"); ax.set_ylabel("MPSRF")
    ax.set_title("MPSRF (solid: theta / range coordinates; dashed: MSM local coefficients)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(out, "mpsrf_all.png"), dpi=130); plt.close(fig)

    # relative error
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, k in enumerate(arms):
        e = C[k]["relerr_edges"]
        ax.plot(0.5 * (e[1:] + e[:-1]), C[k]["relerr_density"], color=f"C{i}", label=k)
    ax.axvline(P[arms[0]]["relerr_tail"]["eps"], color="k", ls="--", label="eps")
    ax.set_xlabel("relative error (tail)"); ax.set_ylabel("density"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "relerr_all.png"), dpi=130); plt.close(fig)

    # relative error against iteration: median over chains, all arms overlaid (runs post-processed after 2026-12-07)
    have = [k for k in arms if "relerr_median" in C[k]]
    if have:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        for i, k in enumerate(arms):
            if k in have:
                ax.plot(C[k]["relerr_median_its"], C[k]["relerr_median"], color=f"C{i}", lw=1.2,
                        label=X.ARMS[k]["label"])
        ax.axhline(P[arms[0]]["relerr_tail"]["eps"], color="k", ls="--", lw=.8, label="eps (noise level)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("iteration (forward solves per chain)"); ax.set_ylabel("relative error, median over chains")
        ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(os.path.join(out, "relerr_median_all.png"), dpi=130); plt.close(fig)

    # fields
    cols = [("logk_mean", "log kappa mean"), ("logk_sd", "log kappa sd"), ("p_mean", "pressure mean"),
            ("p_sd", "pressure sd")]
    f0 = F[arms[0]]
    n = int(f0["grid_n"])
    rng = {c: (min(F[k][f"post_{c}"].min() for k in arms), max(F[k][f"post_{c}"].max() for k in arms))
           for c, _ in cols}
    rng["logk_mean"] = (min(rng["logk_mean"][0], f0["logk_true"].min()), max(rng["logk_mean"][1], f0["logk_true"].max()))
    rng["p_mean"] = (min(rng["p_mean"][0], f0["p_true"].min()), max(rng["p_mean"][1], f0["p_true"].max()))
    fig, ax = plt.subplots(len(arms) + 1, 4, figsize=(15, 3.1 * (len(arms) + 1)), constrained_layout=True)
    for j, (c, t) in enumerate(cols):
        ax[0, j].axis("off")
    FP.contour(ax[0, 0], f0["logk_true"], n, None, *rng["logk_mean"]); ax[0, 0].axis("on"); ax[0, 0].set_title("truth log kappa")
    FP.contour(ax[0, 2], f0["p_true"], n, None, *rng["p_mean"]); ax[0, 2].axis("on"); ax[0, 2].set_title("truth pressure")
    for i, k in enumerate(arms, start=1):
        for j, (c, t) in enumerate(cols):
            cm = FP.CMAP_STD if c.endswith("sd") else None
            cs = FP.contour(ax[i, j], F[k][f"post_{c}"], n, cm, *rng[c])
            ax[i, j].set_title(f"{k}: {t}", fontsize=9)
            if i == len(arms):
                cb = fig.colorbar(cs, ax=ax[:, j], fraction=.02, location="bottom")
                cb.locator = MaxNLocator(5); cb.update_ticks()
    fig.savefig(os.path.join(out, "fields_all.png"), dpi=110); plt.close(fig)

    # table
    rows = []
    for k in arms:
        p = P[k]
        mk = p["mpsrf"].get("range", p["mpsrf"]["native"])
        rows.append(dict(arm=k, method=X.ARMS[k]["label"], n_iter=p["n_iter"], beta=round(p["beta"], 5),
                         ar_target=p["target_ar"], ar=round(p["acceptance"]["mean"], 3),
                         mpsrf_final=round(mk["mpsrf_final"], 3), first_below_1p2=mk["first_below_iteration"],
                         stays_below_1p2=mk["stays_below_from_iteration"],
                         mpsrf_native_final=round(p["mpsrf"]["native"]["mpsrf_final"], 3),
                         relerr_tail_median=p["relerr_tail"]["median"], relerr_tail_q05=p["relerr_tail"]["q05"],
                         relerr_tail_q95=p["relerr_tail"]["q95"],
                         logk_rmse_vs_truth=round(p["fields"]["logk_mean_rmse_vs_truth"], 4),
                         logk_sd_mean=round(p["fields"]["logk_sd_mean"], 4), tail_start=p["tail_start"]))
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    hdr = list(rows[0])
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for r in rows:
            f.write("| " + " | ".join(f"{r[h]:.3g}" if isinstance(r[h], float) else str(r[h]) for h in hdr) + " |\n")
    print(open(os.path.join(out, "summary.md")).read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
