"""
Post-processing of one arm of the redesigned A.12 studies (experiments/run_a12.py).

    python experiments/run_a12_post.py --dir runs/a12_2026-12/compare/P-all [--ref runs/a12_2026-12/grid/n32]

Writes <dir>/post.json and <dir>/fields.npz:
  * crossing_64: iteration at which the 64-chain MPSRF of the common coordinates falls below 1.2
  * crossing_8x8: the same for 8 fixed groups of 8 chains (chains 0-7, 8-15, ...), with median and range
  * acceptance overall and per step-size group (per coefficient / per subdomain for the partial updates)
  * relative error: median over chains of the chain medians, posterior window
  * posterior mean and sd of log kappa (posterior window = the second half of the samples after crossing_64;
    the whole second half of the run if it never crossed)
  * with --ref (the G-all run): sd ratio over all cells and over the interface cells, mean difference in units
    of the reference sd, RMS error of the posterior mean against the true field
"""
import _common  # noqa: F401
import argparse
import json
import os

import numpy as np

from brho import a12study as A
from run_a12 import mpsrf_crossing


def window_start(n_iter, crossing):
    c0 = 0 if crossing is None else crossing
    return int(c0 + (n_iter - c0) // 2)


def field_moments(S, kind, scan, f, start, chunk=2000):
    """Posterior mean and sd of log kappa over the window, accumulated in chunks (the 128 x 128 fields of every
    saved state would not fit in memory at once)."""
    se, fe = int(f["save_every"]), int(f["field_every"])
    if kind == "smooth" and scan != "all":
        src = f["eta"]                                     # (m, n_field, N), stored fields
        j0, make = -(-start // fe), (lambda x: x)
        rows = [(ch, j) for ch in range(src.shape[0]) for j in range(j0, src.shape[1])]
    else:
        src = f["c"]                                       # (m, n_save, dim), fields rebuilt from the state
        j0, make = -(-start // se), (lambda x: S.field(kind, x))
        rows = [(ch, j) for ch in range(src.shape[0]) for j in range(j0, src.shape[1], 4)]   # every 200 iterations
    n, s1, s2 = 0, 0.0, 0.0
    for k in range(0, len(rows), chunk):
        idx = rows[k:k + chunk]
        x = make(np.stack([src[ch, j] for ch, j in idx]).astype(float))
        n += len(x)
        s1 = s1 + x.sum(0)
        s2 = s2 + (x * x).sum(0)
    mean = s1 / n
    return mean, np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0) * n / (n - 1))


def jump_sizes(S, kind, scan, f, start, acc, grp):
    """Expected jump size per iteration (one forward solve), from the step sizes, the acceptance rates over the
    posterior window and the block sizes:  prior units  mean_g AR_g beta_g^2 |g|,
    posterior units  mean_g AR_g beta_g^2 sum_{j in g} 1 / var_j, var_j the posterior variance of native coordinate j
    (theta for the global KLE, the local coefficients c for MSM).  pCN moves each coordinate of an accepted block by
    about beta in prior units; the proxy ignores the shrink term and any dependence of acceptance on the draw."""
    c = f["c"][:, -(-start // int(f["save_every"])):].astype(float)
    var = c.reshape(-1, c.shape[-1]).var(0, ddof=1)
    groups, sidx = A.groups_of(scan, S, c.shape[-1], kind)
    beta = np.asarray(f["s"], float)
    a = acc[:, start:]; g = grp[:, start:]
    ar = [float(a[g == k].mean()) for k in range(len(groups))] if len(groups) > 1 else [float(a.mean())]
    jp = np.mean([ar[k] * beta[sidx[k]] ** 2 * len(groups[k]) for k in range(len(groups))])
    jq = np.mean([ar[k] * beta[sidx[k]] ** 2 * np.sum(1.0 / var[groups[k]]) for k in range(len(groups))])
    return float(jp), float(jq), var


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--ref", default=None)
    a = ap.parse_args(argv)
    summ = json.load(open(os.path.join(a.dir, "summary.json")))
    st = summ["settings"]
    f = np.load(os.path.join(a.dir, "chains.npz"))
    se = int(f["save_every"])
    z = f["z"].astype(float)
    m, n_iter = z.shape[0], f["acc"].shape[1]
    c64, _, _ = mpsrf_crossing(z, se)
    groups = [list(range(g, min(g + 8, m))) for g in range(0, m, 8) if min(g + 8, m) - g >= 2]
    r8 = [mpsrf_crossing(z[g], se) for g in groups]
    c8 = [r[0] for r in r8]
    last8 = [float(r[2][-1]) for r in r8]                  # final MPSRF of each 8-chain group
    c8v = [c for c in c8 if c is not None]
    S = A.Setup(st["n"], msm=st["kind"] != "global" or st["n"] == 32)   # 4 x 4 interface band for the sd ratio
    D = A.Data(S, st["eps"], st["sigma_r"])
    start = window_start(n_iter, c64)
    mean, sd = field_moments(S, st["kind"], st["scan"], f, start)
    grp, acc = f["grp"], f["acc"].astype(float)
    if st["scan"] in ("coord", "coord64"):
        per = [float(acc[grp == g].mean()) for g in range(int(grp.max()) + 1)]
    elif st["scan"].startswith("sub"):
        per = [float(acc[grp == g].mean()) for g in range(16)]
    else:
        per = []
    rel = f["relerr"][:, start:]
    jp, jq, var = jump_sizes(S, st["kind"], st["scan"], f, start, acc, grp)
    post = dict(arm=f"{st['kind']}-{st['scan']}", n=st["n"], frozen_s=np.asarray(f["s"]).tolist(), n_iter=int(n_iter),
                crossing_64=c64, crossing_8x8=c8, final_mpsrf_8x8=last8,
                crossing_8x8_median=float(np.median(c8v)) if c8v else None,
                crossing_8x8_range=[min(c8v), max(c8v)] if c8v else None, n_groups_crossed=len(c8v),
                acceptance=float(acc.mean()), acceptance_window=float(acc[:, start:].mean()),
                acceptance_groups_range=[min(per), max(per)] if per else None, acceptance_groups=per,
                relerr_median=float(np.median(np.median(rel, 1))), window_start=start,
                jump_prior=jp, jump_posterior=jq, posterior_sd_native_median=float(np.median(np.sqrt(var))),
                block_size={"all": None, "coord": 1, "coord64": 1, "sub1": S.local_dim if hasattr(S, "local_dim") else None,
                            "sub16": S.local_dim if hasattr(S, "local_dim") else None}[st["scan"]],
                error_of_mean=float(np.sqrt(np.mean((mean - D.eta_true) ** 2))))
    if a.ref:
        r = np.load(os.path.join(a.ref, "fields.npz"))
        ratio = sd / r["sd"]
        band = S.band if hasattr(S, "band") else np.zeros(S.N, bool)
        post.update(sd_ratio_all=float(ratio.mean()),
                    sd_ratio_interface=float(ratio[band].mean()) if band.any() else None,
                    mean_diff_over_ref_sd=float(np.sqrt(np.mean(((mean - r["mean"]) / r["sd"]) ** 2))))
    np.savez(os.path.join(a.dir, "fields.npz"), mean=mean, sd=sd, eta_true=D.eta_true, p_true=D.p_true, obs=D.idx)
    json.dump(post, open(os.path.join(a.dir, "post.json"), "w"), indent=1)
    print(json.dumps({k: post[k] for k in ("arm", "crossing_64", "crossing_8x8_median", "acceptance")}))


if __name__ == "__main__":
    main()
