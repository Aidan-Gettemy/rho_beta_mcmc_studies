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


def fields(S, kind, scan, f, start):
    se, fe = int(f["save_every"]), int(f["field_every"])
    if kind == "smooth" and scan != "all":
        eta = f["eta"].astype(float)                       # (m, n_field, N)
        j0 = -(-start // fe)
        return eta[:, j0:].reshape(-1, eta.shape[-1])
    c = f["c"].astype(float)                               # (m, n_save, dim)
    j0 = -(-start // se)
    c = c[:, j0::4].reshape(-1, c.shape[-1])               # every 4th saved state (every 200 iterations)
    return S.field(kind, c)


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
    c8 = [mpsrf_crossing(z[g], se)[0] for g in groups]
    c8v = [c for c in c8 if c is not None]
    S = A.Setup(st["n"], msm=st["kind"] != "global" or st["n"] == 32)   # 4 x 4 interface band for the sd ratio
    D = A.Data(S, st["eps"], st["sigma_r"])
    start = window_start(n_iter, c64)
    eta = fields(S, st["kind"], st["scan"], f, start)
    mean, sd = eta.mean(0), eta.std(0, ddof=1)
    grp, acc = f["grp"], f["acc"].astype(float)
    if st["scan"] in ("coord", "coord64"):
        per = [float(acc[grp == g].mean()) for g in range(int(grp.max()) + 1)]
    elif st["scan"].startswith("sub"):
        per = [float(acc[grp == g].mean()) for g in range(16)]
    else:
        per = []
    rel = f["relerr"][:, start:]
    post = dict(arm=f"{st['kind']}-{st['scan']}", n=st["n"], frozen_s=np.asarray(f["s"]).tolist(), n_iter=int(n_iter),
                crossing_64=c64, crossing_8x8=c8,
                crossing_8x8_median=float(np.median(c8v)) if c8v else None,
                crossing_8x8_range=[min(c8v), max(c8v)] if c8v else None, n_groups_crossed=len(c8v),
                acceptance=float(acc.mean()),
                acceptance_groups_range=[min(per), max(per)] if per else None, acceptance_groups=per,
                relerr_median=float(np.median(np.median(rel, 1))), window_start=start,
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
