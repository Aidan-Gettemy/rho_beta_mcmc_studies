"""Pre-flight for re-running a sampler whose chains were lost (e.g. to a scratch purge), so the rerun uses
EXACTLY the KLE basis and synthetic truth of the original run.

Why: a run's setup step loads the basis and truth from $BRHO_ROOT/store/, and rebuilds them when the store is
gone. A rebuild is not guaranteed to be bit-identical (eigenvector signs/order depend on the BLAS): on a
different machine the rebuilt 32x32 basis differed from the committed one by up to 1.03 and the truth changed.
Every run commits a frozen copy (results/<exp>/kle.npz, truth.npz), so this script copies those into the
store under the hash the setup step looks for, then checks that the setup step would load identical objects.

    source cluster/env.sh
    python cluster/preflight_rerun.py                 # check only: files, modules, store state
    python cluster/preflight_rerun.py --seed          # also seed the stores from the committed copies

Default runs: the naive block-pCN E1 (runs/cluster_kle, e1_blocked) and the curve sampler A+B
(runs/cluster_kle_sig2e3, e4_sampler_ab) of the beta-rho paper. Others: --run ROOT:EXP (repeatable).
An existing store file that differs from the committed copy is reported and left alone unless --force.
"""
import argparse
import json
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402

from brho import config as C  # noqa: E402
from brho import store as ST  # noqa: E402
from brho.kle import KLE  # noqa: E402
from brho.problem import Problem, kle_key, truth_key  # noqa: E402
from brho.truth import Synthetic  # noqa: E402

DEFAULT = ["runs/cluster_kle:e1_blocked", "runs/cluster_kle_sig2e3:e4_sampler_ab"]
OK = True


def chk(cond, msg):
    global OK
    print(("  ok    " if cond else "  FAIL  ") + msg)
    OK &= bool(cond)
    return cond


def same(kle_a, kle_b, syn_a, syn_b):
    return (kle_a.T.shape == kle_b.T.shape and np.array_equal(kle_a.T, kle_b.T)
            and np.array_equal(syn_a.logK_true, syn_b.logK_true) and np.array_equal(syn_a.d_p, syn_b.d_p))


def one(root, exp, seed, force):
    run = os.path.join(REPO, root, "results", exp)
    print(f"\n{root} : {exp}")
    files = [os.path.join(run, f) for f in ("manifest.json", "kle.npz", "truth.npz")]
    if not all(chk(os.path.exists(f), os.path.relpath(f, REPO)) for f in files):
        return
    man = json.load(open(files[0]))
    pc = C.from_dict(C.ProblemConfig, man["configs"]["ProblemConfig"])
    N = pc.n ** getattr(pc, "dim", 2)
    store = os.path.join(REPO, root, "store")
    k0, s0 = KLE.load(files[1]), Synthetic.load(files[2])
    for kind, key, src in (("kle", kle_key(pc, N), files[1]), ("truth", truth_key(pc, N), files[2])):
        dst = os.path.join(store, kind, ST.key_hash(key) + ".npz")
        rel = os.path.relpath(dst, REPO)
        if os.path.exists(dst):
            obj = KLE.load(dst) if kind == "kle" else Synthetic.load(dst)
            match = (np.array_equal(obj.T, k0.T) if kind == "kle"
                     else np.array_equal(obj.logK_true, s0.logK_true) and np.array_equal(obj.d_p, s0.d_p))
            if match:
                chk(True, f"store {kind} present and identical to the committed copy ({rel})")
                continue
            if not (seed and force):
                chk(False, f"store {kind} DIFFERS from the committed copy ({rel}); rerun with --seed --force "
                           "to replace it (the old file is kept as .bak)")
                continue
            shutil.move(dst, dst + ".bak")
        elif not seed:
            chk(False, f"store {kind} missing ({rel}): the setup step would REBUILD it, which may not be "
                       "identical; run with --seed")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        with open(dst[:-4] + ".json", "w") as f:
            json.dump(dict(key=key, seeded_from=os.path.relpath(src, REPO)), f, indent=1)
        chk(True, f"store {kind} seeded from {os.path.relpath(src, REPO)} -> {rel}")
    if OK or seed:
        prob = Problem(pc, store=store, log=lambda *a, **k: None)
        chk(same(prob.kle, k0, prob.syn, s0), "setup step would load the committed basis and truth")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", help="ROOT:EXP (default: the paper's E1 and E4 A+B runs)")
    ap.add_argument("--seed", action="store_true", help="copy the committed kle.npz / truth.npz into the store")
    ap.add_argument("--force", action="store_true", help="with --seed: replace a store file that differs")
    a = ap.parse_args()
    os.chdir(REPO)

    print("tracked files")
    import subprocess
    try:
        gone = subprocess.run(["git", "ls-files", "-d"], capture_output=True, text=True).stdout.split()
        chk(not gone, f"{len(gone)} tracked files deleted" + (": restore with "
            "`git ls-files -d -z | xargs -0 git checkout --`" if gone else ""))
    except FileNotFoundError:
        print("  (git not found; skipped)")
    chk(os.path.isdir("logs"), "logs/ exists (SLURM will not create it: mkdir -p logs)")
    print("python modules")
    for m in ("numpy", "scipy", "numba", "mpi4py", "brho.naive", "brho.samplers", "brho.curve"):
        try:
            __import__(m)
            chk(True, m)
        except Exception as e:  # noqa: BLE001
            chk(False, f"{m}: {e}")
    if os.path.exists("runs/cluster_kle_sig2e3/results/e3_curve/kle.npz"):
        e3 = KLE.load("runs/cluster_kle_sig2e3/results/e3_curve/kle.npz")
        e4 = "runs/cluster_kle_sig2e3/results/e4_sampler_ab/kle.npz"
        if os.path.exists(e4):
            chk(np.array_equal(e3.T, KLE.load(e4).T), "E3 curve basis == E4 basis (the E4 setup checks this)")
    for spec in (a.run or DEFAULT):
        root, exp = spec.split(":")
        one(root, exp, a.seed, a.force)
    print("\nALL GOOD: safe to submit" if OK else "\nNOT READY: fix the FAIL lines above (paste them if unsure)")
    sys.exit(0 if OK else 1)


if __name__ == "__main__":
    main()
