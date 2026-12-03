"""Writes the self-contained sbatch scripts of the Example-2 MSM study (docs/ex2_msm_experiment.md):
    cluster/slurm/ex2_prerun.sbatch      pre-run checks (KLE, ranks, prior test, solver timing)
    cluster/slurm/ex2_<arm>.sbatch       one per arm: warm-up, production to N_ITER, post-processing
    cluster/slurm/ex2_compare.sbatch     comparison of all arms
    cluster/submit_ex2.sh                submits all of them (arms after the pre-run checks, the comparison after the arms)
    python cluster/gen_ex2_sbatch.py     (run from the repo root; outputs committed)"""
import os
import sys

sys.path.insert(0, os.getcwd())
from brho.msmex2 import ARMS  # noqa: E402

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
N_ITER=200000
# Arm {arm}: {label}; target acceptance {target:.0%}, one step size for the whole arm.
# Warm-up: 20,000 iterations from prior draws (seeds [7, chain, 0]), step adapted toward the target; frozen
# beta = median over the 64 chains of the geometric-mean step over the last 30% of the warm-up.
# Production: fresh prior draws (seeds [7, chain, 1]), beta frozen; theta (and the local coefficients c) saved every
# 50 iterations; checkpoints every 20,000 iterations.  Data: truth seed 2029, eps = 0.001, 512 checkerboard
# pressures, relative-error likelihood; banded Cholesky forward solver.
python experiments/run_ex2_chains.py --arm {arm} --chains 64 --workers 64 --n-warm 20000 --n-iter "$N_ITER" \\
    --seg-len 20000 --save-every 50 --seed0 7 --eps 0.001 --data-seed 2029 --s-min 1e-4 --out "$OUT"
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

os.makedirs("cluster/slurm", exist_ok=True)
open("cluster/slurm/ex2_prerun.sbatch", "w").write(
    HEAD.format(cpus=1, time="00:20:00", name="ex2_prerun", desc="Pre-run checks (KLE, ranks of B, prior test, solver).")
    + PRERUN.format(root=ROOT))
arm_jobs = []
for arm, spec in ARMS.items():
    name = f"ex2_{arm}"
    open(f"cluster/slurm/{name}.sbatch", "w").write(
        HEAD.format(cpus=64, time="01:30:00", name=name, desc=f"Arm {arm}: {spec['label']}.")
        + ARM.format(root=ROOT, arm=arm, label=spec["label"], target=spec["target"]))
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
