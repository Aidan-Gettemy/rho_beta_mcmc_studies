#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --partition=g1mig
#SBATCH --time=00:30:00
#SBATCH -J msm-gaussianity-diagnostic
#SBATCH -o logs/msm-gaussianity-diagnostic-%j.out
#
# Gaussianity diagnostic for the covariance correction (experiments/msm_gaussianity_diagnostic.py; LOG.md 2026-12-05):
# skewness and excess kurtosis of the MSM samples along the directions where the prior tilt I - Sigma^-1 is largest.
# Reads the five runs the correction was applied to; no forward solves.  Writes gaussianity.json into each report folder.
# Submit from the repo root:   sbatch cluster/slurm/msm_gaussianity_diagnostic.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
set +u
module load miniconda/24.11.1 2>/dev/null || true
ENV=/home/arg210006/.conda/envs/gd24_numba
source activate "$ENV" || { eval "$(conda shell.bash hook)" && conda activate "$ENV"; }
set -u
if [ "${CONDA_PREFIX:-}" != "$ENV" ]; then echo "ERROR: conda environment $ENV was not activated" >&2; exit 1; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH=$PWD:${PYTHONPATH:-}:$PWD/experiments

S=runs/msm_local_kle_2026-11
R=reports/msm_precision_correction
#       chains                              dim  save  burn     report folder
RUNS=( "$S/exp2_primal_raw                  4    100   50000    $R/d4_64chains"
       "$S/exp2_6_primal_raw_d6             6    50    50000    $R/d6_64chains"
       "$S/dd_end/l0.1/p/i-16_t2026         0    40    450000   $R/dd_end_l0.1_p_t2026"
       "$S/dd_end/l0.1/p/i-16_t2027         0    40    450000   $R/dd_end_l0.1_p_t2027"
       "$S/dd_end/l0.1/p/i-16_t2028         0    40    450000   $R/dd_end_l0.1_p_t2028" )
fail=0
for x in "${RUNS[@]}"; do
    read -r chains dim every burn out <<< "$x"
    if [ ! -f "$chains/chains.npz" ]; then echo "SKIP: no $chains/chains.npz"; fail=1; continue; fi
    echo "== $chains"
    python experiments/msm_gaussianity_diagnostic.py --chains "$chains" --primal-dim "$dim" --save-every "$every" \
        --burn "$burn" --out "$out" || fail=1
done
echo "done; failures: $fail.  Return reports/msm_precision_correction/*/gaussianity.json"
exit $fail
