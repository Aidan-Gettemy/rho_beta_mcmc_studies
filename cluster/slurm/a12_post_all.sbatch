#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64            # one chain per core
#SBATCH --mem=128G
#SBATCH --partition=g1mig             # override: sbatch --partition=cpu-preempt ...
#SBATCH --time=06:00:00
#SBATCH -J a12_post_all
#SBATCH -o logs/a12_post_all-%j.out
#
# A.12: rerun the post-processing of every finished run (adds the jump sizes), no sampling.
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

ROOT=runs/a12_2026-12
for d in $ROOT/grid/* $ROOT/compare/*; do
    [ -f "$d/summary.json" ] && [ -f "$d/chains.npz" ] || { echo "skip $d"; continue; }
    case "$d" in
        $ROOT/grid/*) python experiments/run_a12_post.py --dir "$d" ;;
        *)            python experiments/run_a12_post.py --dir "$d" --ref $ROOT/grid/grid-n32 ;;
    esac
done
