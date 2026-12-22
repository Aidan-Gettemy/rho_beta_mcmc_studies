#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64            # one chain per core
#SBATCH --mem=128G
#SBATCH --partition=g1mig             # override: sbatch --partition=cpu-preempt ...
#SBATCH --time=08:00:00
#SBATCH -J a12_A-one64
#SBATCH -o logs/a12_A-one64-%j.out
#
# Redesigned A.12 (comparison), arm A-one64: smooth field, one coefficient at a time, one step size per coefficient
# Pilot -> freeze -> production from new prior draws, early stop at max(2 x crossing, crossing + 50k).
# Submit from the repo root:   sbatch cluster/slurm/a12_A-one64.sbatch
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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/numba_cache_$SLURM_JOB_ID
export PYTHONPATH=$PWD:${PYTHONPATH:-}:$PWD/experiments

OUT=runs/a12_2026-12/compare/A-one64
python experiments/run_a12.py --n 32 --kind smooth --scan coord64 --chains 64 --workers 64 --max-iter 4000000 --out "$OUT"
python experiments/run_a12_post.py --dir "$OUT" --ref runs/a12_2026-12/grid/grid-n32
