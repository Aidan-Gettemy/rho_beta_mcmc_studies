#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8             # five single-process estimates run side by side; raise to 64 if the partition wants whole nodes
#SBATCH --mem=48G
#SBATCH --partition=g1mig
#SBATCH --time=03:00:00
#SBATCH -J dd_end_iact_t2026
#SBATCH -o logs/dd_end_iact_t2026-%j.out
#
# dd_end study: integrated autocorrelation time (IACT) and ESS of the ell 0.1, 4 x 4, truth 2026 runs (experiments/iact_ess.py).
# DD runs: one tau per block (--blocks); global runs: one tau for the 64 coefficients (--key theta), thinned 4 x further (spacing 160).
# Writes RUN/post/iact.json for each run.  i-16-DD-H already has one (collected 2026-12-04).
# Submit from the repo root:   sbatch cluster/slurm/dd_end_iact_t2026.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# ---- conda environment (explicit, checked) -------------------------------------------------
set +u
module load miniconda/24.11.1 2>/dev/null || true
ENV=/home/arg210006/.conda/envs/gd24_numba
source activate "$ENV" || { eval "$(conda shell.bash hook)" && conda activate "$ENV"; }
set -u
if [ "${CONDA_PREFIX:-}" != "$ENV" ]; then
    echo "ERROR: conda environment $ENV was not activated (python: $(command -v python))" >&2
    exit 1
fi
echo "python: $(command -v python)"; python -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"

# ---- one thread per process ------------------------------------------------------------------
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=$PWD:${PYTHONPATH:-}:$PWD/experiments

D=runs/msm_local_kle_2026-11/dd_end/l0.1
declare -A ARGS=(
    [p/i-16-DD_t2026]="--blocks"                       # DD, pressure only
    [pf/j-16-DD_t2026]="--blocks"                      # DD, Robin + Gibbs
    [pf/j-16-DD-H_t2026]="--blocks"                    # DD overlap, Robin + Gibbs
    [p/c_t2026]="--key theta --extra-thin 4"           # global pCN, pressure only
    [pf/d_t2026]="--key theta --extra-thin 4"          # global pCN, pressure + flux
)
pids=()
for r in "${!ARGS[@]}"; do
    if [ ! -f "$D/$r/chains.npz" ]; then echo "SKIP $r: no chains.npz"; continue; fi
    log="logs/iact_$(echo "$r" | tr '/' '_')-$SLURM_JOB_ID.out"
    python experiments/iact_ess.py "$D/$r" ${ARGS[$r]} > "$log" 2>&1 &
    pids+=($!)
    echo "started $r (pid $!, log $log)"
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "done; failures: $fail"
exit $fail
