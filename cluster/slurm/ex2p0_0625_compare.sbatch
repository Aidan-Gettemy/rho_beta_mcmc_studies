#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --partition=g1mig
#SBATCH --time=00:20:00
#SBATCH -J ex2p0_0625_compare
#SBATCH -o logs/ex2p0_0625_compare-%j.out
#
# Example-2 MSM study (docs/ex2_msm_experiment.md).  Likelihood precision x0.0625. Comparison of all arms in runs/ex2_msm_2026-12_p0_0625.
# Submit from the repo root:   sbatch cluster/slurm/ex2p0_0625_compare.sbatch      (all: bash cluster/submit_ex2.sh)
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
python experiments/run_ex2_compare.py --root runs/ex2_msm_2026-12_p0_0625
