"""Acceptance rate and median rho over the tail of one arm, run where the chains are (reads traces and the w column only, no coefficients).

    python experiments/s80k_rho_acc.py --exp-tag s80k_glam1

For every window [tail_start, end) (default 40000 -> 80000 and 40000 -> 100000) writes into tables/e6_glam_<tag>/rho_acc.json:
  acceptance   fraction of accepted moves of all chains over the window: all moves, and the global and local moves separately
               (plain pCN has global moves only); also the spread of the per-chain rates
  rho          median, 16 % and 84 % quantiles of rho = exp(mu_rho + s_rho * w) = exp(0.75 w) over every 10th iteration of the window pooled over
               the chains (the samples of the MPSRF), and the median of the per-chain medians with their range
w is the whitened rho coordinate stored with the chain; the state at iteration t is the record that covers t.
"""
import _common  # noqa: F401
import argparse
import json
import os

import numpy as np

from brho import io
from brho.glam.post import load_chain, n_iterations


MU_RHO, S_RHO = 0.0, 0.75      # the prior of GlamModel (brho/glam/model.py): rho = exp(mu_rho + s_rho * w); not imported, to keep this script free of the solver stack


def rho_of_w(w):
    return np.exp(MU_RHO + S_RHO * np.asarray(w, float))


def per_iteration(ch):
    """w of the state at every iteration (records cover iterations start .. start + count - 1)."""
    N = n_iterations(ch)
    idx = np.empty(N, dtype=np.int64)
    for j, (s, c) in enumerate(zip(ch["start"], ch["count"])):
        idx[s:s + c] = j
    return np.asarray(ch["w"], float)[idx]


def window_stats(chains, t0, t1, stride=10):
    """chains: list of dicts with per-iteration 'acc' (0/1), 'kind' (0 global, 1 local) and 'w'. -> summary dict for iterations t0 <= t < t1."""
    acc_all, acc_g, acc_l, rho_all, rho_med = [], [], [], [], []
    n_moves = dict(all=0, global_=0, local=0)
    for c in chains:
        sl = slice(t0, min(t1, len(c["acc"])))
        a, k = np.asarray(c["acc"][sl], float), np.asarray(c["kind"][sl])
        acc_all.append(a.mean())
        acc_g.append(a[k == 0].mean() if (k == 0).any() else np.nan)
        acc_l.append(a[k == 1].mean() if (k == 1).any() else np.nan)
        r = rho_of_w(c["w"][sl][::stride])
        rho_all.append(r); rho_med.append(np.median(r))
    pooled = np.concatenate(rho_all)
    f = lambda x: None if np.all(np.isnan(x)) else float(np.nanmean(x))  # noqa: E731
    return dict(start=t0, end=t1, chains=len(chains),
                acceptance=dict(all=f(acc_all), global_=f(acc_g), local=f(acc_l),
                                per_chain_min=float(np.nanmin(acc_all)), per_chain_max=float(np.nanmax(acc_all))),
                rho=dict(median=float(np.median(pooled)), q16=float(np.quantile(pooled, 0.16)), q84=float(np.quantile(pooled, 0.84)),
                         per_chain_median_median=float(np.median(rho_med)), per_chain_median_min=float(np.min(rho_med)),
                         per_chain_median_max=float(np.max(rho_med)), samples=int(pooled.size)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-tag", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--chains", type=int, default=24)
    ap.add_argument("--tail-start", type=int, default=40000)
    ap.add_argument("--ends", type=int, nargs="+", default=[80000, 100000])
    ap.add_argument("--stride", type=int, default=10)
    args = ap.parse_args()
    if args.root:
        os.environ["BRHO_ROOT"] = args.root
    elif "BRHO_ROOT" not in os.environ and os.path.isdir(os.path.join(io.REPO, "runs", "cluster", "results")):
        os.environ["BRHO_ROOT"] = os.path.join(io.REPO, "runs", "cluster")
    exp = io.EXP_GLAM + f"_{args.exp_tag}"
    out = io.results_dir(exp)
    chains = []
    for r in range(args.chains):
        ch = load_chain(out, r, theta=False)
        chains.append(dict(acc=np.asarray(ch["acc"]), kind=np.asarray(ch["kind"]), w=per_iteration(ch)))
        del ch
    n = min(len(c["acc"]) for c in chains)
    res = dict(exp=exp, windows=[window_stats(chains, args.tail_start, min(e, n), args.stride) for e in args.ends if e <= n])
    tables = io.tables_dir(exp)
    os.makedirs(tables, exist_ok=True)
    with open(os.path.join(tables, "rho_acc.json"), "w") as f:
        json.dump(res, f, indent=1)
    for w in res["windows"]:
        print(f"{exp} [{w['start']}, {w['end']}): acceptance {w['acceptance']['all']:.3f} (global {w['acceptance']['global_']}, local {w['acceptance']['local']}), "
              f"rho median {w['rho']['median']:.3f} [{w['rho']['q16']:.3f}, {w['rho']['q84']:.3f}]")


if __name__ == "__main__":
    main()
