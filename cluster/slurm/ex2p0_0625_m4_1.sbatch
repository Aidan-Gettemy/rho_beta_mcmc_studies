#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=32G
#SBATCH --partition=g1mig
#SBATCH --time=02:40:00
#SBATCH -J ex2p0_0625_m4_1
#SBATCH -o logs/ex2p0_0625_m4_1-%j.out
#
# Example-2 MSM study (docs/ex2_msm_experiment.md).  Likelihood precision x0.0625. Arm m4_1: MSM 4x4, one coefficient at a time.
# Submit from the repo root:   sbatch cluster/slurm/ex2p0_0625_m4_1.sbatch      (all: bash cluster/submit_ex2.sh)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
set +u
module load miniconda/24.11.1 2>/dev/null || true
ENV=/home/arg210006/.conda/envs/gd24_numba
source activate "$ENV" || { eval "$(conda shell.bash hook)" && conda activate "$ENV"; }
set -u
if [ "${CONDA_PREFIX:-}" != "$ENV" ]; then
    echo "ERROR: conda environment $ENV was not activated (python: $(command -v python))" >&2
    exit 1
fi
echo "python: $(command -v python)"; python -c "import numpy, scipy; print('numpy', numpy.__version__)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/numba_cache_$SLURM_JOB_ID
export PYTHONPATH=$PWD:${PYTHONPATH:-}
python tests/run_tests.py test_dirichlet test_fv test_msmex2
OUT=runs/ex2_msm_2026-12_p0_0625/m4_1
# Production length per chain (TOTAL, not added).  TO EXTEND THIS RUN: copy this script, raise N_ITER (e.g. 400000)
# and submit the copy.  The warm-up is not repeated (beta.json is kept), every chain continues from its checkpoint,
# and the result equals a run made straight to the new N_ITER.  Keep every other flag unchanged (they are checked
# against $OUT/manifest.json).
N_ITER=5000000
# Arm m4_1: MSM 4x4, one coefficient at a time; target acceptance 50%, one step size for the whole arm.
# Warm-up: 20,000 iterations from prior draws (seeds [7, chain, 0]), step adapted toward the target; frozen
# beta = median over the 64 chains of the geometric-mean step over the last 30% of the warm-up.
# Production: fresh prior draws (seeds [7, chain, 1]), beta frozen; theta (and the local coefficients c) saved every
# 50 iterations; checkpoints every 20,000 iterations.  Data: truth seed 2029, eps = 0.001, 512 checkerboard
# pressures, relative-error likelihood with precision x0.0625; banded Cholesky forward solver.
python experiments/run_ex2_chains.py --arm m4_1 --chains 64 --workers 64 --n-warm 20000 --n-iter "$N_ITER" \
    --seg-len 20000 --save-every 50 --seed0 7 --eps 0.001 --data-seed 2029 --s-min 1e-4 --lik-scale 0.0625 --out "$OUT"
# Post-processing: burn-in 10,000 iterations (relative-error posterior, posterior fields, samples use iterations
# >= 10,000); posterior fields from every 500th iteration after burn-in, all chains; MPSRF from iteration 0 (group
# convention, burn-in not applied) with log-spaced curve points.
python experiments/run_ex2_post.py --dir "$OUT" --tail-start 10000 --field-stride 2500 --trace-chains 8 --seed 11
