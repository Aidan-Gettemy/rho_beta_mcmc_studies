#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64            # one chain per core
#SBATCH --mem=64G
#SBATCH --partition=g1mig             # override: sbatch --partition=cpu-preempt ...
#SBATCH --time=08:00:00
#SBATCH -J a12r2_A-sub16-t39
#SBATCH -o logs/a12r2_A-sub16-t39-%j.out
#
# A.12 round 2, A-sub16-t39: smooth field, one subdomain at a time, step per subdomain, target 39%
# Pilot -> freeze -> production from new prior draws, early stop at max(2 x crossing, crossing + 50k).
# Submit from the repo root:   sbatch cluster/slurm/a12_U-all.sbatch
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

OUT=runs/a12_2026-12/compare/A-sub16-t39
rm -rf "$OUT"                     # redone from scratch
python experiments/run_a12.py --n 32 --kind smooth --scan sub16 --chains 64 --workers 64 --max-iter 2000000 --stop-groups --target 0.39 --out "$OUT"
python experiments/run_a12_post.py --dir "$OUT" --ref runs/a12_2026-12/grid/grid-n32
