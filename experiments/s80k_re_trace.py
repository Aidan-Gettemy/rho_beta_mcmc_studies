"""Per-iteration relative error of the concentration to the data, averaged over the chains of one arm (run where the chains are).

    python experiments/s80k_re_trace.py --exp-tag s80k_glam1

RE_conc = ||c_sim - c_data|| / ||c_data|| over all cells and output times, of the current state of each chain at each iteration
(trace_re_conc written by the sampler; the same quantity as data_re in field_comparison.json).  For every iteration the mean, median,
10 % and 90 % quantiles and the minimum over the chains are taken.  Writes tables/e6_glam_<tag>/re_trace.npz (float32 arrays mean, median,
p10, p90, min, max, and re_dp_mean for the pressure drop; entry i belongs to iteration i); the chains are not copied.
"""
import _common  # noqa: F401
import argparse
import os

import numpy as np

from brho import io
from brho.glam.post import load_chain, n_iterations


def aggregate(traces):
    """traces: (chains, iterations) array (NaN where a state has no valid RE) -> dict of per-iteration statistics over the chains."""
    a = np.asarray(traces, float)
    if not np.isfinite(a).any():
        raise ValueError("the chains hold no finite relative error (no RE trace, or a backend without data)")
    q = lambda p: np.nanpercentile(a, p, axis=0)  # noqa: E731
    return dict(mean=np.nanmean(a, 0), median=np.nanmedian(a, 0), p10=q(10), p90=q(90), min=np.nanmin(a, 0), max=np.nanmax(a, 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-tag", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--chains", type=int, default=24)
    ap.add_argument("--n-iter", type=int, default=None, help="check that every chain has exactly this many iterations")
    args = ap.parse_args()
    if args.root:
        os.environ["BRHO_ROOT"] = args.root
    elif "BRHO_ROOT" not in os.environ and os.path.isdir(os.path.join(io.REPO, "runs", "cluster", "results")):
        os.environ["BRHO_ROOT"] = os.path.join(io.REPO, "runs", "cluster")
    exp = io.EXP_GLAM + f"_{args.exp_tag}"
    out = args.out_dir or io.results_dir(exp)
    rc, rd = [], []
    for r in range(args.chains):
        ch = load_chain(out, r, theta=False)
        if ch["re_conc"] is None:
            raise SystemExit(f"{exp}: rank {r} has no relative-error trace (run made before it was added)")
        N = n_iterations(ch)
        if args.n_iter is not None and N != args.n_iter:
            raise SystemExit(f"{exp}: rank {r} has {N} iterations, expected {args.n_iter}")
        if ch["re_conc"].size != N:
            raise SystemExit(f"{exp}: rank {r}: RE trace has {ch['re_conc'].size} entries for {N} iterations")
        rc.append(np.asarray(ch["re_conc"], float)); rd.append(np.asarray(ch["re_dp"], float))
        del ch
    st = aggregate(np.array(rc))
    tables = io.tables_dir(exp)
    os.makedirs(tables, exist_ok=True)
    path = os.path.join(tables, "re_trace.npz")
    np.savez_compressed(path, **{k: v.astype(np.float32) for k, v in st.items()}, re_dp_mean=np.nanmean(np.array(rd), 0).astype(np.float32),
                        chains=args.chains)
    m = st["mean"]
    print(f"{exp}: {m.size} iterations, {args.chains} chains; mean RE_conc over chains: it 1000 {m[1000]:.4f}, it 10000 {m[10000]:.4f}, "
          f"last {m[-1]:.4f}; written {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
