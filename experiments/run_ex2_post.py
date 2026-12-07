"""
Post-processing of one arm of the Example-2 MSM study (experiments/run_ex2_chains.py).  Reads <dir>/chains/ and writes
<dir>/post/:

    acceptance.png        AR histogram (500-iteration blocks, all chains) and AR per scan group, with the target
    relerr.png            relative error ||d - O p|| / ||d||: traces (median and 5-95% over chains) and the posterior
                          histogram from the tail (iterations >= --tail-start), with the noise level eps
    traces.png            theta_1 and theta_2 (global coordinates) against iteration, --trace-chains chains, truth
    samples.png           truth and posterior log-permeability samples from the tail of three chains
    fields.png            strided posterior pointwise mean and standard deviation of log kappa and of the pressure
                          (samples every --field-stride iterations of the tail, all chains), with the truth
    mpsrf_<name>.png      MPSRF and max-PSRF curves (native state, and range coordinates for the MSM arms)
    curves.npz            the MPSRF curves (for the comparison script)
    fields.npz            the posterior field statistics
    post_summary.json     all numbers above, and how MPSRF/PSRF were computed

--tail-start is the burn-in: the relative-error posterior, the posterior fields and the samples use iterations
>= --tail-start (default 10,000, agreed 2026-12-03).  The MPSRF is NOT affected: it is computed from iteration 0.
--n-iter restricts the analysis to the first n iterations (e.g. to compare at equal cost after an extension).

    python experiments/run_ex2_post.py --dir runs/ex2_msm_2026-12/m4_s
"""
import _common  # noqa: F401
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from brho import msmex2 as X  # noqa: E402
from brho.mpsrf import mpsrf_curve, convergence_iteration, log_ks  # noqa: E402
import msm_fieldplots as FP  # noqa: E402

MPSRF_SKIP, MPSRF_LEVEL = 2, 1.2


def mpsrf_method(se):
    return (f"MPSRF/PSRF in the group's MATLAB convention (brho/mpsrf.py, computeMPSRFcurve). Samples: the chain state "
            f"saved every {se} iterations (before that iteration's proposal), from iteration 0 of the production run "
            f"(after the warm-up; no burn-in removed). The window starts at the first saved sample and GROWS to the end; "
            f"it uses every {MPSRF_SKIP}nd saved sample; curve points are log-spaced (150 points, brho.mpsrf.log_ks) and "
            f"none is ignored. For each window, with m chains and n samples per chain: W = mean within-chain covariance "
            f"(divisor n-1), B/n = covariance of the chain means (divisor m-1), MPSRF = sqrt((n-1)/n + (m+1)/m "
            f"lambda_max(W^-1 B/n)); PSRF_i = sqrt(V_ii/W_ii), V = (n-1)/n W + (m+1)/m B/n, reported PSRF = max_i PSRF_i. "
            f"Not split-chain. x axis = iteration of the last sample in the window = forward solves per chain. "
            f"Reported: final value, first iteration below {MPSRF_LEVEL} (linear interpolation) and the iteration from "
            f"which the curve stays below {MPSRF_LEVEL} (first point after the last one at or above it). "
            f"Coordinates: 'native' = the sampler's state (global theta, 64, for ga/g1; local coefficients c, 64, for "
            f"the MSM arms); 'range' = V_+^T theta, theta = B c, for the MSM arms (rank of B B^T: 57 for 2x2, 51 for "
            f"4x4), because theta itself lives in that subspace and its W is singular.")


def stays_below(its, c, level=MPSRF_LEVEL):
    c = np.asarray(c, float)
    bad = np.flatnonzero(~(c < level))
    if len(bad) == 0:
        return float(its[0])
    j = int(bad[-1]) + 1
    return float(its[j]) if j < len(c) else None


def mpsrf_entry(x, se, name, fdir, curves):
    """x (m, n, dim): saved samples from iteration 0."""
    cur = mpsrf_curve(x, skip=MPSRF_SKIP, iter_burn=1, ks=log_ks(x.shape[1]))
    its = (cur["k"] - 1).astype(float) * se
    curves[f"{name}_its"], curves[f"{name}_mpsrf"], curves[f"{name}_psrf"] = its, cur["mpsrf"], cur["psrf"]
    res = dict(dim=int(x.shape[2]), n_samples=int(x.shape[1]), mpsrf_final=float(cur["mpsrf"][-1]),
               psrf_max_final=float(cur["psrf"][-1]),
               first_below_iteration=convergence_iteration(its, cur["mpsrf"], MPSRF_LEVEL, ignore_first=0),
               stays_below_from_iteration=stays_below(its, cur["mpsrf"]))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(its, cur["mpsrf"], label="MPSRF")
    ax.plot(its, cur["psrf"], label="max PSRF", alpha=.7)
    ax.axhline(MPSRF_LEVEL, color="0.5", ls=":")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("iteration (forward solves per chain)")
    ax.set_title(f"{name} (dim {x.shape[2]}, {x.shape[0]} chains)")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(fdir, f"mpsrf_{name}.png"), dpi=130); plt.close(fig)
    return res


def load_all(d, n_iter=None):
    cdirs = sorted(os.path.join(d, "chains", f) for f in os.listdir(os.path.join(d, "chains")))
    parts = [X.load_chain(c, n_iter) for c in cdirs]
    n = min(len(p["relerr"]) for p in parts)
    if any(len(p["relerr"]) != n for p in parts):
        print(f"warning: chains have different lengths; using the first {n} iterations of each", flush=True)
    se = len(parts[0]["relerr"]) // len(parts[0]["theta"])
    Z = {k: np.stack([p[k][:n] for p in parts]) for k in ("relerr", "acc", "phi")}
    Z["theta"] = np.stack([p["theta"][:n // se] for p in parts]).astype(float)
    if "c" in parts[0]:
        Z["c"] = np.stack([p["c"][:n // se] for p in parts]).astype(float)
    return Z, n, se


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--n-iter", type=int, default=None, help="use only the first n iterations")
    ap.add_argument("--tail-start", type=int, default=10000, help="burn-in: first iteration of the tail (MPSRF unaffected)")
    ap.add_argument("--field-stride", type=int, default=500, help="iterations between posterior field samples")
    ap.add_argument("--trace-chains", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--cmap", default=None)
    ap.add_argument("--cmap-std", default=None)
    a = ap.parse_args(argv)
    man = json.load(open(os.path.join(a.dir, "manifest.json")))
    beta = json.load(open(os.path.join(a.dir, "beta.json")))
    name = man["arm"]
    G = X.GlobalSetup()
    arm = X.Arm(name, G)
    data = X.Ex2Data(G, man["eps"], man["data_seed"], man.get("lik_scale", 1.0))
    Z, n, se = load_all(a.dir, a.n_iter)
    m = Z["relerr"].shape[0]
    tail = a.tail_start
    if not 0 <= tail < n:
        raise SystemExit(f"--tail-start {tail} is outside the run (0..{n - 1})")
    if a.field_stride % se:
        raise SystemExit("--field-stride must be a multiple of save_every")
    fdir = os.path.join(a.dir, "post"); os.makedirs(fdir, exist_ok=True)
    res = dict(arm=name, label=X.ARMS[name]["label"], chains=int(m), n_iter=int(n), save_every=int(se),
               tail_start=int(tail), beta=beta["beta"], target_ar=X.ARMS[name]["target"],
               data=data.summary(), rank_BBt=None if arm.basis is None else arm.basis.rank)

    # ---- 1. acceptance
    acc = Z["acc"].astype(float)
    nb = n // 500
    ab = acc[:, :nb * 500].reshape(m, nb, 500).mean(2)
    grp = np.arange(n) % arm.ng
    acc_g = np.array([acc[:, grp == g].mean() for g in range(arm.ng)])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].hist(ab.ravel(), bins=40, color="C0"); ax[0].axvline(arm.target, color="k", ls=":")
    ax[0].set_xlabel("acceptance rate (500-iteration blocks, all chains)"); ax[0].set_title(f"{name}: AR")
    ax[1].bar(np.arange(arm.ng), acc_g, color="C0"); ax[1].axhline(arm.target, color="k", ls=":")
    ax[1].set_xlabel("scan group (coordinate or subdomain)"); ax[1].set_ylabel("AR")
    fig.tight_layout(); fig.savefig(os.path.join(fdir, "acceptance.png"), dpi=130); plt.close(fig)
    res["acceptance"] = dict(mean=float(acc.mean()), chain_min=float(acc.mean(1).min()),
                             chain_max=float(acc.mean(1).max()), block_sd=float(ab.std()),
                             group_min=float(acc_g.min()), group_max=float(acc_g.max()), per_group=acc_g.tolist())

    # ---- 2. relative error: traces and tail posterior
    rel = Z["relerr"].astype(float)
    stp = max(1, n // 4000)
    x = np.arange(0, n, stp)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].semilogy(x, np.median(rel[:, ::stp], 0), label="median over chains")
    ax[0].fill_between(x, np.percentile(rel[:, ::stp], 5, 0), np.percentile(rel[:, ::stp], 95, 0), alpha=.3,
                       label="5-95%")
    ax[0].axhline(data.eps, color="C3", ls="--", label="eps (noise level)")
    ax[0].axvline(tail, color="k", ls=":", label="tail start")
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("relative error"); ax[0].legend(fontsize=8)
    rt = rel[:, tail:]
    ax[1].hist(rt.ravel(), bins=80, density=True, color="C0")
    ax[1].axvline(data.eps, color="C3", ls="--", label="eps")
    ax[1].axvline(data.relerr_truth, color="k", ls=":", label="truth")
    ax[1].set_xlabel(f"relative error, iterations >= {tail}"); ax[1].legend(fontsize=8)
    ax[1].set_title(f"{name}: posterior of the relative error (tail)")
    fig.tight_layout(); fig.savefig(os.path.join(fdir, "relerr.png"), dpi=130); plt.close(fig)
    q = np.percentile(rt, [5, 25, 50, 75, 95])
    res["relerr_tail"] = dict(mean=float(rt.mean()), sd=float(rt.std()), q05=q[0], q25=q[1], median=q[2], q75=q[3],
                              q95=q[4], chain_median_min=float(np.median(rt, 1).min()),
                              chain_median_max=float(np.median(rt, 1).max()),
                              relerr_at_truth=float(data.relerr_truth), eps=data.eps)
    # median over chains of the relative error at log-spaced iterations (for the overlaid comparison figure)
    med_its = np.unique(np.clip(np.round(np.logspace(0, np.log10(n), 800)).astype(int) - 1, 0, n - 1))
    med_rel = np.median(rel[:, med_its], 0)
    edges = np.linspace(np.percentile(rt, 0.1), np.percentile(rt, 99.9), 81)
    hist_counts = np.histogram(rt.ravel(), edges, density=True)[0]

    # ---- 3. MPSRF
    curves, mp = {}, {}
    th = Z["theta"]
    if arm.basis is None:
        mp["native"] = mpsrf_entry(th, se, "native", fdir, curves)
    else:
        mp["native"] = mpsrf_entry(Z["c"], se, "native", fdir, curves)
        mp["range"] = mpsrf_entry(th @ arm.basis.V_plus, se, "range", fdir, curves)
    res["mpsrf"], res["mpsrf_method"] = mp, mpsrf_method(se)
    np.savez_compressed(os.path.join(fdir, "curves.npz"), relerr_edges=edges, relerr_density=hist_counts,
                        relerr_median_its=med_its + 1, relerr_median=med_rel, **curves)

    # ---- 4. theta traces (global coordinates)
    kc = min(a.trace_chains, m)
    xs = np.arange(th.shape[1]) * se
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for j in range(2):
        for c in range(kc):
            ax[j].plot(xs, th[c, :, j], lw=.6)
        ax[j].axhline(data.theta_true[j], color="k", ls="--", lw=1)
        ax[j].set_ylabel(f"theta_{j + 1}")
    ax[1].set_xlabel("iteration"); ax[0].set_title(f"{name}: theta traces ({kc} chains; dashed = truth)")
    fig.tight_layout(); fig.savefig(os.path.join(fdir, "traces.png"), dpi=130); plt.close(fig)

    # ---- 5. posterior fields (strided tail samples, all chains)
    j0, js = int(np.ceil(tail / se)), a.field_stride // se
    ths = th[:, j0::js].reshape(-1, G.r)
    lk = ths @ G.T.T
    pr = np.empty_like(lk)
    for i in range(len(lk)):
        pr[i] = G.solve(lk[i])
    np.savez_compressed(os.path.join(fdir, "fields.npz"), grid_n=G.n, logk_true=data.logk_true, p_true=data.p_true,
                        phases=np.array(["post"]), post_logk_mean=lk.mean(0), post_logk_sd=lk.std(0),
                        post_p_mean=pr.mean(0), post_p_sd=pr.std(0), post_n=len(lk), stride=a.field_stride,
                        tail_start=tail)
    F = dict(np.load(os.path.join(fdir, "fields.npz")))
    FP.plot_fields(F, "post", G.n, os.path.join(fdir, "fields.png"), a.cmap, a.cmap_std)
    res["fields"] = dict(n_samples=int(len(lk)), stride=a.field_stride,
                         logk_mean_rmse_vs_truth=float(np.sqrt(np.mean((lk.mean(0) - data.logk_true) ** 2))),
                         logk_sd_mean=float(lk.std(0).mean()), p_sd_mean=float(pr.std(0).mean()),
                         p_mean_rmse_vs_truth=float(np.sqrt(np.mean((pr.mean(0) - data.p_true) ** 2))))

    # ---- 6. posterior samples
    rng = np.random.default_rng(a.seed)
    chains = rng.choice(m, min(3, m), replace=False)
    picks = np.linspace(j0, th.shape[1] - 1, 3).astype(int)
    fields = [data.logk_true] + [G.T @ th[c, j] for c in chains for j in picks]
    lo, hi = min(f.min() for f in fields), max(f.max() for f in fields)
    fig, ax = plt.subplots(len(chains), 4, figsize=(14, 3.3 * len(chains)), constrained_layout=True)
    ax = np.atleast_2d(ax)
    for r_, c in enumerate(chains):
        cs = FP.contour(ax[r_, 0], data.logk_true, G.n, None, lo, hi); ax[r_, 0].set_title("truth", fontsize=9)
        for k, j in enumerate(picks):
            FP.contour(ax[r_, k + 1], G.T @ th[c, j], G.n, None, lo, hi)
            ax[r_, k + 1].set_title(f"chain {c}, iteration {j * se}", fontsize=9)
    fig.colorbar(cs, ax=ax, fraction=.02)
    fig.suptitle(f"{name}: log-permeability samples from the tail")
    fig.savefig(os.path.join(fdir, "samples.png"), dpi=110); plt.close(fig)

    json.dump(res, open(os.path.join(fdir, "post_summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("mpsrf_method", "data")}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
