"""Writes the self-contained sbatch scripts of the Example-2 MSM study (docs/ex2_msm_experiment.md):
    cluster/slurm/ex2_prerun.sbatch      pre-run checks (KLE, ranks, prior test, solver timing)
    cluster/slurm/ex2_<arm>.sbatch       one per arm: warm-up, production to N_ITER, post-processing
    cluster/slurm/ex2_compare.sbatch     comparison of all arms
    cluster/submit_ex2.sh                submits all of them (arms after the pre-run checks, the comparison after the arms)
    python cluster/gen_ex2_sbatch.py     (run from the repo root; outputs committed)

With --lik-scale K (e.g. 2): the same study with the likelihood precision multiplied by K and the same data, in
runs/ex2_msm_2026-12_p<K>/; scripts cluster/slurm/ex2p<K>_<arm>.sbatch and cluster/submit_ex2_p<K>.sh. Each arm runs
straight to its final length (1M; 5M for the one-coefficient arms g1, m2_1, m4_1), with a new warm-up (the posterior,
and so the step size, changes with K). No pre-run job: the KLE, the bases and the data do not depend on K."""
import argparse
import os
import sys

sys.path.insert(0, os.getcwd())
from brho.msmex2 import ARMS, ARMS_ORIGINAL  # noqa: E402

ROOT = "runs/ex2_msm_2026-12"

HEAD = """#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem=32G
#SBATCH --partition=g1mig
#SBATCH --time={time}
#SBATCH -J {name}
#SBATCH -o logs/{name}-%j.out
#
# Example-2 MSM study (docs/ex2_msm_experiment.md).  {desc}
# Submit from the repo root:   sbatch cluster/slurm/{name}.sbatch      (all: bash cluster/submit_ex2.sh)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
set +u
module load miniconda/24.11.1 2>/dev/null || true
ENV=/home/arg210006/.conda/envs/gd24_numba
source activate "$ENV" || {{ eval "$(conda shell.bash hook)" && conda activate "$ENV"; }}
set -u
if [ "${{CONDA_PREFIX:-}}" != "$ENV" ]; then
    echo "ERROR: conda environment $ENV was not activated (python: $(command -v python))" >&2
    exit 1
fi
echo "python: $(command -v python)"; python -c "import numpy, scipy; print('numpy', numpy.__version__)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/numba_cache_$SLURM_JOB_ID
export PYTHONPATH=$PWD:${{PYTHONPATH:-}}
"""

ARM = """python tests/run_tests.py test_dirichlet test_fv test_msmex2
OUT={root}/{arm}
# Production length per chain (TOTAL, not added).  TO EXTEND THIS RUN: copy this script, raise N_ITER (e.g. 400000)
# and submit the copy.  The warm-up is not repeated (beta.json is kept), every chain continues from its checkpoint,
# and the result equals a run made straight to the new N_ITER.  Keep every other flag unchanged (they are checked
# against $OUT/manifest.json).
N_ITER={n_iter}
# Arm {arm}: {label}; target acceptance {target:.0%}, one step size for the whole arm.
# Warm-up: 20,000 iterations from prior draws (seeds [7, chain, 0]), step adapted toward the target; frozen
# beta = median over the 64 chains of the geometric-mean step over the last 30% of the warm-up.
# Production: fresh prior draws (seeds [7, chain, 1]), beta frozen; theta (and the local coefficients c) saved every
# 50 iterations; checkpoints every 20,000 iterations.  Data: truth seed 2029, eps = 0.001, 512 checkerboard
# pressures, relative-error likelihood{likdesc}; banded Cholesky forward solver.
python experiments/run_ex2_chains.py --arm {arm} --chains 64 --workers 64 --n-warm 20000 --n-iter "$N_ITER" \\
    --seg-len 20000 --save-every 50 --seed0 7 --eps 0.001 --data-seed 2029 --s-min 1e-4{lik} --out "$OUT"
# Post-processing: burn-in 10,000 iterations (relative-error posterior, posterior fields, samples use iterations
# >= 10,000); posterior fields from every 500th iteration after burn-in, all chains; MPSRF from iteration 0 (group
# convention, burn-in not applied) with log-spaced curve points.
python experiments/run_ex2_post.py --dir "$OUT" --tail-start 10000 --field-stride 500 --trace-chains 8 --seed 11
"""

PRERUN = """python tests/run_tests.py test_dirichlet test_fv test_msmex2
python experiments/ex2_prerun.py --out {root}/prerun --prior-sweeps 5000
"""

COMPARE = """python experiments/run_ex2_compare.py --root {root}
"""

ap = argparse.ArgumentParser()
ap.add_argument("--lik-scale", type=float, default=None, help="likelihood precision factor (default: the original study)")
ap.add_argument("--arms", nargs="*", default=None, help="only these arms (default: all ARMS)")
ap.add_argument("--n-iter", type=int, default=1000000, help="first run length of every arm except one-coefficient")
ap.add_argument("--n-iter-coord", type=int, default=5000000, help="first run length of g1, m2_1, m4_1")
cl = ap.parse_args()
os.makedirs("cluster/slurm", exist_ok=True)

if cl.lik_scale is not None:
    K = cl.lik_scale
    if K == 1:      # extra arms of the original study (e.g. gb16, gb4): original folder and names
        tag, root, desc = "", ROOT, ""
    else:
        tag = f"p{K:g}".replace(".", "_"); root = f"{ROOT}_{tag}"; desc = f"Likelihood precision x{K:g}. "
    long_arms = {"g1", "m2_1", "m4_1"}           # one coefficient at a time: --n-iter-coord; all others: --n-iter
    jobs = []
    for arm in (cl.arms or list(ARMS)):
        spec = ARMS[arm]
        n_iter = cl.n_iter_coord if arm in long_arms else cl.n_iter
        name = f"ex2{tag}_{arm}"
        minutes = 60 + 20 * n_iter // 1000000
        stride = 500 * max(1, n_iter // 1000000)
        body = ARM.format(root=root, arm=arm, label=spec["label"], target=spec["target"], n_iter=n_iter,
                          lik="" if K == 1 else f" --lik-scale {K:g}", likdesc="" if K == 1 else f" with precision x{K:g}")
        body = body.replace("--field-stride 500", f"--field-stride {stride}")
        open(f"cluster/slurm/{name}.sbatch", "w").write(
            HEAD.format(cpus=64, time=f"{minutes // 60:02d}:{minutes % 60:02d}:00", name=name,
                        desc=f"{desc}Arm {arm}: {spec['label']}.") + body)
        jobs.append(name)
    cname = f"ex2{tag}_compare" if tag else "ex2_compare_extra"
    open(f"cluster/slurm/{cname}.sbatch", "w").write(
        HEAD.format(cpus=1, time="00:20:00", name=cname, desc=f"{desc}Comparison of all arms in {root}.")
        + COMPARE.format(root=root))
    sub = ["#!/bin/bash",
           f"# Example-2 MSM study with the likelihood precision x{K:g} (same data).  Repo root: bash cluster/submit_ex2_{tag}.sh   (DRY=1 prints only)",
           "# All arms start at once; the comparison runs after all arms succeed.",
           "set -euo pipefail", 'cd "$(dirname "$0")/.."', "mkdir -p logs",
           "sub() { if [ -n \"${DRY:-}\" ]; then echo \"sbatch $*\" >&2; echo 0; else sbatch --parsable \"$@\"; fi; }",
           "IDS=\"\"", "for a in " + " ".join(jobs) + "; do",
           "    J=$(sub cluster/slurm/$a.sbatch); echo \"$a: $J\"; IDS=\"$IDS:$J\"", "done",
           f"C=$(sub --dependency=afterok$IDS cluster/slurm/{cname}.sbatch); echo \"{cname}: $C\"", ""]
    subname = f"cluster/submit_ex2_{tag}.sh" if tag else "cluster/submit_ex2_extra_" + "_".join(cl.arms or []) + ".sh"
    sub[1] = f"# Example-2 MSM study, {desc or 'original precision, '}arms {' '.join(cl.arms or list(ARMS))} (same data).  Repo root: bash {subname}   (DRY=1 prints only)"
    open(subname, "w").write("\n".join(sub))
    os.chmod(subname, 0o755)
    print("\n".join(jobs + [cname]))
    sys.exit(0)

os.makedirs("cluster/slurm", exist_ok=True)
open("cluster/slurm/ex2_prerun.sbatch", "w").write(
    HEAD.format(cpus=1, time="00:20:00", name="ex2_prerun", desc="Pre-run checks (KLE, ranks of B, prior test, solver).")
    + PRERUN.format(root=ROOT))
arm_jobs = []
for arm in ARMS_ORIGINAL:
    spec = ARMS[arm]
    name = f"ex2_{arm}"
    open(f"cluster/slurm/{name}.sbatch", "w").write(
        HEAD.format(cpus=64, time="01:30:00", name=name, desc=f"Arm {arm}: {spec['label']}.")
        + ARM.format(root=ROOT, arm=arm, label=spec["label"], target=spec["target"], n_iter=200000, lik="", likdesc=""))
    arm_jobs.append(name)
open("cluster/slurm/ex2_compare.sbatch", "w").write(
    HEAD.format(cpus=1, time="00:20:00", name="ex2_compare", desc="Comparison of all arms (figures and summary table).")
    + COMPARE.format(root=ROOT))
sub = ["#!/bin/bash",
       "# Submit the Example-2 MSM study (docs/ex2_msm_experiment.md).  Repo root: bash cluster/submit_ex2.sh   (DRY=1 prints only)",
       "# The arms start after the pre-run checks succeed; the comparison runs after all arms succeed.",
       "set -euo pipefail", 'cd "$(dirname "$0")/.."', "mkdir -p logs",
       "sub() { if [ -n \"${DRY:-}\" ]; then echo \"sbatch $*\" >&2; echo 0; else sbatch --parsable \"$@\"; fi; }",
       "PRE=$(sub cluster/slurm/ex2_prerun.sbatch); echo \"ex2_prerun: $PRE\"",
       "IDS=\"\"", "for a in " + " ".join(arm_jobs) + "; do",
       "    J=$(sub --dependency=afterok:$PRE cluster/slurm/$a.sbatch); echo \"$a: $J\"; IDS=\"$IDS:$J\"", "done",
       "C=$(sub --dependency=afterok$IDS cluster/slurm/ex2_compare.sbatch); echo \"ex2_compare: $C\"", ""]
open("cluster/submit_ex2.sh", "w").write("\n".join(sub))
os.chmod("cluster/submit_ex2.sh", 0o755)
print("\n".join(["ex2_prerun"] + arm_jobs + ["ex2_compare"]))
