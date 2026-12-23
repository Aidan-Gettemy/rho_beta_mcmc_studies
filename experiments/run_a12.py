"""
One arm of the redesigned Appendix A.12 studies (brho/a12study.py, docs/grid_and_comparison_redesign.md).

Pilot (adaptation) -> freeze (median over chains of each step size) -> production from NEW prior draws with the
frozen step sizes, run in segments with an optional early stop on the 64-chain MPSRF of the common coordinates.

    python experiments/run_a12.py --n 32 --kind proj --scan all --out runs/a12_2026-12/compare/P-all

Writes <out>/pilot.json, <out>/chains.npz and <out>/state.pkl (checkpointed after every segment) and
<out>/summary.json.  A rerun with the same --out resumes from the last checkpoint (preemptible partitions,
requeued jobs): a finished pilot is not repeated, and production continues from the saved chain states.
chains.npz: z (m, n_save, 64) common coordinates every save_every iterations, c (native state, same times),
relerr / acc / grp (m, n_iter), s (frozen step sizes), eta (m, n_field, N) for the history-dependent arms.
MPSRF convention: as run_msm_post.py (window from the first saved sample, skip 2, a curve point every 15 saved
samples, interpolated first crossing below 1.2 ignoring the first 10 points).
"""
import _common  # noqa: F401  (first: pins threads before NumPy loads)
import argparse
import json
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np

from brho import a12study as A
from brho.mpsrf import convergence_iteration, mpsrf_curve

SKIP, STEP = 2, 15
_G = {}


def _init(n, msm, eps, sigma_r):
    _G["S"] = A.Setup(n, msm=msm)
    _G["D"] = A.Data(_G["S"], eps, sigma_r)


def _fresh(job):
    kind, scan, seed0, chain, s, target = job
    st = A.init_state(_G["S"], _G["D"], kind, scan, seed0, chain, s)
    if target is not None:
        st["target"] = target
    return st


def _seg(job):
    st, n_iter, n_adapt, save_every, field_every = job
    return A.run_segment(_G["S"], _G["D"], st, n_iter, n_adapt, save_every, field_every)


def stop_point(z, save_every, a, m):
    """(64-chain crossing, iteration to stop at), or (None, None) before the 64-chain crossing.
    Base rule: max(2 x crossing, crossing + min_extra).  With --stop-groups, keep going while any 8-chain group
    has not crossed, up to group_cap x the 64-chain crossing; once all have crossed, the base rule applies."""
    c64 = mpsrf_crossing(z, save_every)[0]
    if c64 is None:
        return None, None
    stop = max(2 * c64, c64 + a.min_extra)
    if a.stop_groups:
        c8 = [mpsrf_crossing(z[g:g + 8], save_every)[0] for g in range(0, m, 8)]
        if any(c is None for c in c8):
            stop = max(stop, a.group_cap * c64)
        else:
            stop = max(stop, max(c8))
    return c64, int(min(a.max_iter, stop))


def mpsrf_crossing(z, save_every):
    cur = mpsrf_curve(np.asarray(z, float), skip=SKIP, step=STEP, iter_burn=1)
    its = (cur["k"] - 1) * save_every
    return convergence_iteration(its, cur["mpsrf"], 1.2, ignore_first=10), its, cur["mpsrf"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--kind", required=True, choices=A.FIELDS)
    ap.add_argument("--scan", required=True, choices=A.SCANS)
    ap.add_argument("--chains", type=int, default=64)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--eps", type=float, default=A.EPS)
    ap.add_argument("--sigma-r", type=float, default=None, help="default eps / sqrt(M)")
    ap.add_argument("--pilot-iter", type=int, default=None, help="default 20000 (all) / 50000 (partial updates)")
    ap.add_argument("--s0", type=float, default=None, help="default 0.05 (all) / 0.3 (partial updates)")
    ap.add_argument("--max-iter", type=int, default=2000000)
    ap.add_argument("--segment", type=int, default=10000)
    ap.add_argument("--min-extra", type=int, default=50000, help="stop at max(2 x crossing, crossing + this)")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--target", type=float, default=None,
                    help="acceptance target (default 0.25 all at once, 0.50 partial updates)")
    ap.add_argument("--stop-groups", action="store_true",
                    help="also wait until all 8-chain groups cross, up to --group-cap x the 64-chain crossing")
    ap.add_argument("--group-cap", type=float, default=4.0)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--field-every", type=int, default=1000)
    ap.add_argument("--seed0", type=int, default=7)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    part = a.scan != "all"
    a.pilot_iter = (50000 if part else 20000) if a.pilot_iter is None else a.pilot_iter
    a.s0 = (0.3 if part else 0.05) if a.s0 is None else a.s0
    os.makedirs(a.out, exist_ok=True)
    msm = a.kind != "global"
    n_steps = {"sub16": 16, "coord64": A.R}.get(a.scan, 1)
    t0 = time.time()
    with Pool(a.workers or a.chains, initializer=_init, initargs=(a.n, msm, a.eps, a.sigma_r)) as pool:
        ckpt = os.path.join(a.out, "state.pkl")
        acc = {k: [[] for _ in range(a.chains)] for k in ("z", "c", "relerr", "acc", "grp", "eta")}
        crossing, stop_at, done = None, a.max_iter, 0
        if os.path.exists(ckpt):
            # ---------------- resume production from the last checkpoint
            ck = pickle.load(open(ckpt, "rb"))
            sts, frozen, done, crossing, stop_at = ck["sts"], ck["frozen"], ck["done"], ck["crossing"], ck["stop_at"]
            f = np.load(os.path.join(a.out, "chains.npz"))
            for k in acc:
                if k in f.files:
                    arr = f[k]              # read once: each f[k] re-reads the whole array, and a per-chain
                    for ch in range(a.chains):  # f[k][ch] would keep one full copy alive per chain (64x memory)
                        acc[k][ch].append(arr[ch])
                    del arr
            z = np.stack([np.concatenate(acc["z"][ch]) for ch in range(a.chains)])
            if not a.no_early_stop:
                c64, st_new = stop_point(z, a.save_every, a, a.chains)
                if st_new is not None:
                    crossing, stop_at = c64, max(st_new, done)
            print(f"resumed at {done} iterations (crossing {crossing}, stop at {stop_at})", flush=True)
        else:
            if os.path.exists(os.path.join(a.out, "pilot.json")):
                frozen = np.array(json.load(open(os.path.join(a.out, "pilot.json")))["frozen_s"])
                print("pilot found: frozen step sizes", np.round(frozen, 4), flush=True)
            else:
                # ---------------- pilot
                sts = pool.map(_fresh, [(a.kind, a.scan, a.seed0, ch, [a.s0] * n_steps, a.target) for ch in range(a.chains)])
                res = pool.map(_seg, [(st, a.pilot_iter, a.pilot_iter, a.save_every, a.field_every) for st in sts])
                s_final = np.array([r[1]["s"] for r in res])                     # (m, n_steps)
                # freeze at the geometric mean over chains of each chain's step size averaged (in log) over the
                # second half of the pilot: not tied to the adapter's x1.25 lattice, unlike a median
                logs = np.array([np.log(r[0]["s_hist"][len(r[0]["s_hist"]) // 2:]).mean(0) for r in res])
                frozen = np.exp(logs.mean(0))
                half = a.pilot_iter // 2
                pilot = dict(settings=vars(a), frozen_s=frozen.tolist(), s_final_min=s_final.min(0).tolist(),
                             s_final_max=s_final.max(0).tolist(),
                             acc_second_half=float(np.mean([r[0]["acc"][half:].mean() for r in res])),
                             sec=time.time() - t0)
                json.dump(pilot, open(os.path.join(a.out, "pilot.json"), "w"), indent=1)
                print("pilot done: frozen step sizes", np.round(frozen, 4), "acc", round(pilot["acc_second_half"], 3),
                      flush=True)
            # ---------------- production from new prior draws
            sts = pool.map(_fresh, [(a.kind, a.scan, a.seed0 + 1000, ch, frozen, a.target) for ch in range(a.chains)])
        while done < stop_at:
            n_seg = min(a.segment, stop_at - done)
            res = pool.map(_seg, [(st, n_seg, 0, a.save_every, a.field_every) for st in sts])
            sts = [r[1] for r in res]
            for ch, (o, _) in enumerate(res):
                for k in acc:
                    x = o["eta" if k == "eta" else k]
                    if x.size:              # a short last segment can hold no saved sample or field: its empty
                        acc[k][ch].append(x)  # array is 1-D and would break the concatenation
            done += n_seg
            z = np.stack([np.concatenate(acc["z"][ch]) for ch in range(a.chains)])
            last = float("nan")
            if z.shape[1] > (STEP + 1) * 2:
                crossing, _, cur = mpsrf_crossing(z, a.save_every)
                last = float(cur[-1])
                if crossing is not None and not a.no_early_stop:
                    # nested windows: a curve point never changes once computed, so crossings are final
                    stop_at = max(done, stop_point(z, a.save_every, a, a.chains)[1])
            print(f"{done} iterations, MPSRF {last:.3f}, crossing {crossing}, stop at {stop_at}, "
                  f"{time.time() - t0:.0f} s", flush=True)
            tmp = os.path.join(a.out, "chains.tmp.npz")
            np.savez(tmp, s=frozen, save_every=a.save_every, field_every=a.field_every,
                     **{k: np.stack([np.concatenate(acc[k][ch]) for ch in range(a.chains)]) for k in acc
                        if sum(len(x) for x in acc[k][0])})
            pickle.dump(dict(sts=sts, frozen=frozen, done=done, crossing=crossing, stop_at=stop_at),
                        open(ckpt + ".tmp", "wb"))
            os.replace(tmp, os.path.join(a.out, "chains.npz"))     # chains and states replaced together
            os.replace(ckpt + ".tmp", ckpt)
    summary = dict(settings=vars(a), frozen_s=frozen.tolist(),
                   n_iter=done, crossing_64=crossing, stopped_early=done < a.max_iter, sec=time.time() - t0)
    _init(a.n, False, a.eps, a.sigma_r)
    summary["data"] = _G["D"].summary()
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("done", json.dumps({k: summary[k] for k in ("n_iter", "crossing_64", "stopped_early")}))


if __name__ == "__main__":
    main()
