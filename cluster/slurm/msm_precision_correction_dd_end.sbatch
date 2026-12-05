#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=g1mig
#SBATCH --time=01:00:00
#SBATCH -J msm-precision-correction-dd-end
#SBATCH -o logs/msm-precision-correction-dd-end-%j.out
#
# Covariance (precision) correction of the MSM posterior, applied to the dd_end runs at ell 0.1, pressure only, three truths
# (experiments/msm_precision_correction.py; LOG.md 2026-12-04).  No sampling: reads the existing 64-chain runs.
#   MSM     dd_end/l0.1/p/i-16_t<truth>   primal_raw, 4 x 4 blocks, 95% local energy = 6 local modes (p = 96, rank B = 64)
#   global  dd_end/l0.1/p/c_t<truth>      global pCN reference (post/fields.npz)
# Run settings (summary.json of both): 32 x 32, ell 0.1, KLE energy 0.966 (r = 64), 512 checkerboard pressure data,
# data noise 3.64% per datum (data_relerr 0.0364), likelihood sigma_rel = 0.0364 / sqrt(512) = 0.0016086679, data seed = truth,
# step size from the pilot run then frozen (adapt 0), 1,500,000 iterations, state saved every 40, burn-in 450,000 (30%).
# Writes reports/msm_precision_correction/dd_end_l0.1_p_t<truth>/ (figure, summary.json).
# Submit from the repo root:   sbatch cluster/slurm/msm_precision_correction_dd_end.sbatch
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

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH=$PWD:${PYTHONPATH:-}:$PWD/experiments

D=runs/msm_local_kle_2026-11/dd_end/l0.1/p
fail=0
for t in 2026 2027 2028; do
    msm=$D/i-16_t$t
    ref=$D/c_t$t/post/fields.npz
    if [ ! -f "$msm/chains.npz" ]; then echo "SKIP t$t: no $msm/chains.npz"; fail=1; continue; fi
    if [ ! -f "$ref" ]; then echo "SKIP t$t: no $ref"; fail=1; continue; fi
    echo "== truth $t"
    python experiments/msm_precision_correction.py --chains "$msm" --primal-dim 0 --save-every 40 --burn 450000 \
        --sigma-rel 0.0016086679 --data-relerr 0.0364 --data-seed "$t" --gn-points 8 --ref "$ref" \
        --out reports/msm_precision_correction/dd_end_l0.1_p_t$t || fail=1
done
echo "done; failures: $fail.  Return only reports/msm_precision_correction/dd_end_l0.1_p_t*/ (no chains.npz)."
exit $fail
