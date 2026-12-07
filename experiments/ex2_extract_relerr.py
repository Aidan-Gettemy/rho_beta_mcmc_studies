"""Extract relative-error traces of the Example-2 arms for the paper figure (run where the chains are).

For every arm: at about 600 log-spaced iterations, the 2.5% and 97.5% quantiles of the relative error over the 64
chains, and the full-resolution value of one randomly chosen chain (seeded, recorded) at about 3,000 log-spaced
iterations. Reads one chain at a time (the one-at-a-time arms have 5M iterations per chain). Writes a small npz.

    python experiments/ex2_extract_relerr.py --root runs/ex2_msm_2026-12 --out runs/ex2_msm_2026-12/compare/relerr_traces.npz
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from brho import msmex2 as X

ARMS = ["ga", "g1", "m2_a", "m4_a", "m2_1", "m4_1", "m2_s", "m4_s"]


def logpts(n, k):
    return np.unique(np.clip(np.round(np.logspace(0, np.log10(n), k)).astype(int) - 1, 0, n - 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="*", default=ARMS)
    ap.add_argument("--n-band", type=int, default=600)
    ap.add_argument("--n-chain", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    out, eps = {}, None
    for arm in a.arms:
        cd = os.path.join(a.root, arm, "chains")
        cdirs = sorted(os.path.join(cd, f) for f in os.listdir(cd))
        pick = int(rng.integers(len(cdirs)))
        lens = []
        rows, one = [], None
        for i, c in enumerate(cdirs):
            rel = X.load_chain(c)["relerr"]
            lens.append(len(rel))
            if i == 0:
                n = len(rel); ib = logpts(n, a.n_band); ic = logpts(n, a.n_chain)
            rows.append(np.asarray(rel[:n], float)[ib])
            if i == pick:
                one = np.asarray(rel[:n], float)[ic]
            del rel
        V = np.stack(rows)
        out[f"{arm}_its"] = ib + 1
        out[f"{arm}_q025"], out[f"{arm}_q975"] = np.quantile(V, [0.025, 0.975], axis=0)
        out[f"{arm}_median"] = np.median(V, axis=0)
        out[f"{arm}_chain_its"] = ic + 1
        out[f"{arm}_chain"] = one
        out[f"{arm}_chain_id"] = pick
        out[f"{arm}_n_chains"] = len(cdirs)
        print(f"{arm}: {len(cdirs)} chains, {n} iterations, chain {pick} shown", flush=True)
        if eps is None:
            eps = json.load(open(os.path.join(a.root, arm, "manifest.json")))["eps"]
    out["eps"] = eps
    np.savez_compressed(a.out, **out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
