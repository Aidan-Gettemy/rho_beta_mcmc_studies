"""
Chains of one arm of the Example-2 MSM study (brho/msmex2.py, docs/ex2_msm_experiment.md).

Two phases, one process per chain, the same chain seeds in every arm:
  1. warm-up (skipped if <out>/beta.json exists): --n-warm iterations from prior draws (seed stream [seed0, chain, 0]),
     one step size adapted toward the arm's target AR; the arm's beta = median over chains of the geometric-mean step
     over the last 30% of the warm-up.  Writes beta.json and warmup.npz.
  2. production: fresh prior draws (stream [seed0, chain, 1]), beta frozen, run to --n-iter.  Each chain is
     checkpointed in <out>/chains/chain_XXX/ every --seg-len iterations.

EXTENDING A RUN: rerun the same command with a larger --n-iter.  The warm-up is not repeated, each chain continues
from its checkpoint, and the result is identical to a run made straight to the larger --n-iter.  The settings that
define the run (arm, data, seeds, beta, save grid) are checked against <out>/manifest.json; a mismatch stops the job.

    python experiments/run_ex2_chains.py --arm m4_s --chains 64 --n-iter 200000 --out runs/ex2_msm_2026-12/m4_s
"""
import _common  # noqa: F401  (first: pins threads before NumPy loads)
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from brho import msmex2 as X

_G = {}


def _init(a):
    G = X.GlobalSetup()
    _G["G"], _G["arm"] = G, X.Arm(a.arm, G)
    _G["data"] = X.Ex2Data(G, a.eps, a.data_seed, a.lik_scale)
    _G["a"] = a


def _warm(chain):
    a = _G["a"]
    return X.warmup_chain(_G["arm"], _G["data"], a.seed0, chain, a.n_warm, a.s0, a.s_min)


def _prod(job):
    chain, beta = job
    a = _G["a"]
    t = time.time()
    C = X.Chain(_G["arm"], _G["data"], os.path.join(a.out, "chains", "chain_%03d" % chain), a.seed0, chain, beta,
                a.save_every)
    it0 = C.it
    C.run_to(a.n_iter, a.seg_len)
    return dict(chain=chain, it_start=it0, it_end=C.it, sec=time.time() - t)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=list(X.ARMS))
    ap.add_argument("--chains", type=int, default=64)
    ap.add_argument("--n-warm", type=int, default=20000)
    ap.add_argument("--n-iter", type=int, required=True, help="production iterations per chain (total, not added)")
    ap.add_argument("--seg-len", type=int, default=20000)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--s0", type=float, default=None, help="initial warm-up step (default: the arm's)")
    ap.add_argument("--s-min", type=float, default=1e-4)
    ap.add_argument("--eps", type=float, default=X.EPS)
    ap.add_argument("--lik-scale", type=float, default=1.0,
                    help="multiplies the likelihood precision 1/(eps^2 ||d||^2); the data are unchanged")
    ap.add_argument("--data-seed", type=int, default=X.SEED)
    ap.add_argument("--seed0", type=int, default=7)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    workers = a.workers or min(a.chains, os.cpu_count())
    ident = dict(arm=a.arm, spec=X.ARMS[a.arm], chains=a.chains, n_warm=a.n_warm, save_every=a.save_every,
                 eps=a.eps, data_seed=a.data_seed, seed0=a.seed0, s_min=a.s_min,
                 s0=a.s0 if a.s0 is not None else X.ARMS[a.arm]["s0"],
                 problem=dict(n=X.N_GRID, ell=list(X.ELL), r=X.R, nq=X.NQ, local_dim=X.LOCAL_DIM.get(X.ARMS[a.arm]["blocks"])))
    if a.lik_scale != 1.0:          # only recorded when used, so manifests of earlier runs still match
        ident["lik_scale"] = a.lik_scale
    mpath = os.path.join(a.out, "manifest.json")
    if os.path.exists(mpath):
        old = json.load(open(mpath))
        if old != json.loads(json.dumps(ident)):
            raise SystemExit(f"{mpath} does not match this command's settings:\n old {old}\n new {ident}")
    else:
        json.dump(ident, open(mpath, "w"), indent=1)
    t0 = time.time()
    bpath = os.path.join(a.out, "beta.json")
    with Pool(workers, _init, (a,)) as pool:
        if not os.path.exists(bpath):
            res = pool.map(_warm, range(a.chains))
            beta, per_chain = X.frozen_step([r["s_hist"] for r in res])
            acc_last = [float(r["acc"][int(0.7 * a.n_warm):].mean()) for r in res]
            np.savez_compressed(os.path.join(a.out, "warmup.npz"), s_hist=np.stack([r["s_hist"] for r in res]),
                                acc=np.stack([r["acc"] for r in res]), relerr=np.stack([r["relerr"] for r in res]))
            json.dump(dict(beta=beta, rule="median over chains of exp(mean(log s)) over the last 30% of the warm-up",
                           per_chain=per_chain, target=X.ARMS[a.arm]["target"], n_warm=a.n_warm,
                           warmup_acc_last30_mean=float(np.mean(acc_last)),
                           warmup_sec=time.time() - t0), open(bpath, "w"), indent=1)
        beta = json.load(open(bpath))["beta"]
        print(f"{a.arm}: beta = {beta:.5g}", flush=True)
        t1 = time.time()
        prod = pool.map(_prod, [(k, beta) for k in range(a.chains)])
    spath = os.path.join(a.out, "summary.json")
    summ = json.load(open(spath)) if os.path.exists(spath) else dict(runs=[])
    _init(a)
    summ.update(arm=a.arm, label=X.ARMS[a.arm]["label"], beta=beta, n_iter=a.n_iter, data=_G["data"].summary(),
                rank=None if _G["arm"].basis is None else _G["arm"].basis.rank)
    summ["runs"].append(dict(n_iter=a.n_iter, it_start=min(p["it_start"] for p in prod), wall_sec=time.time() - t1,
                             sec_per_chain=float(np.mean([p["sec"] for p in prod])), workers=workers,
                             argv=sys.argv[1:] if argv is None else argv))
    json.dump(summ, open(spath, "w"), indent=1)
    print(json.dumps(summ["runs"][-1]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
