#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --partition=g1mig
#SBATCH --time=00:20:00
#SBATCH -J ex2_prerun
#SBATCH -o logs/ex2_prerun-%j.out
#
# Example-2 MSM study (docs/ex2_msm_experiment.md).  Pre-run checks (KLE, ranks of B, prior test, solver).
# Submit from the repo root:   sbatch cluster/slurm/ex2_prerun.sbatch      (all: bash cluster/submit_ex2.sh)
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
python experiments/ex2_prerun.py --out runs/ex2_msm_2026-12/prerun --prior-sweeps 5000
