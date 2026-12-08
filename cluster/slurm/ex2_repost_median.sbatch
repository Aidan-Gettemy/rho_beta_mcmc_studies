#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --partition=g1mig
#SBATCH --time=04:00:00
#SBATCH -J ex2_repost
#SBATCH -o logs/ex2_repost-%j.out
#
# Example-2 MSM study (docs/ex2_msm_experiment.md), original likelihood width.  Reruns the post-processing of the eight
# original arms so that curves.npz gains the median relative error per iteration (added 2026-12-07), then the
# comparison of all arms in runs/ex2_msm_2026-12 (incl. gb16, gb4 if they have finished), which draws the overlaid
# figure compare/relerr_median_all.png.  Reads the chains only; the other post outputs are recomputed with the same
# settings and seed as the original runs, so they do not change.
# Submit from the repo root, after the gb16 / gb4 jobs have finished:
#     sbatch cluster/slurm/ex2_repost_median.sbatch
# or right away, waiting for them:   sbatch --dependency=afterok:<gb16 job id>:<gb4 job id> cluster/slurm/ex2_repost_median.sbatch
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
for a in ga m2_a m4_a m2_s m4_s; do          # 1M iterations: field stride 500, as in their own jobs
    echo "== post $a"; python experiments/run_ex2_post.py --dir runs/ex2_msm_2026-12/$a --tail-start 10000 --field-stride 500 --trace-chains 8 --seed 11
done
for a in g1 m2_1 m4_1; do                    # 5M iterations: field stride 2500, as in their extension jobs
    echo "== post $a"; python experiments/run_ex2_post.py --dir runs/ex2_msm_2026-12/$a --tail-start 10000 --field-stride 2500 --trace-chains 8 --seed 11
done
echo "== compare"
python experiments/run_ex2_compare.py --root runs/ex2_msm_2026-12
