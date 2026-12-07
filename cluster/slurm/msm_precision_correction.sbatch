#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64            # only used if chains have to be re-sampled (one worker per chain)
#SBATCH --mem=32G
#SBATCH --partition=g1mig
#SBATCH --time=01:00:00
#SBATCH -J msm-precision-correction
#SBATCH -o logs/msm-precision-correction-%j.out
#
# Precision correction of the primal MSM posterior towards the global-prior posterior
# (experiments/msm_precision_correction.py; LOG.md 2026-12-04).  Two cases, 64 chains each:
#   d4  4 local modes per block (p = 64, rank B = 58: 6 null directions, assumed uninformed by the data)
#       chains: runs/msm_local_kle_2026-11/exp2_primal_raw         (saved every 100 iterations)
#   d6  6 local modes per block (p = 96, rank B = 64: no null directions, no assumption)
#       chains: runs/msm_local_kle_2026-11/exp2_6_primal_raw_d6    (saved every 50 iterations)
# Both runs already exist on the cluster with these settings (kind primal_raw, 64 chains, 100k iterations,
# adapt 10k, sigma_rel 0.003, data seed 2026, seed0 7).  The sampler is deterministic given the seeds, so the
# correction is applied to those chains.  If a chains.npz is missing, the run is re-sampled with the same
# settings into runs/msm_local_kle_2026-11/precision_correction/<case> (the original run folder is not touched).
# Burn 50,000 iterations (both runs converge by 45k).  Reference: exp1_global/post/fields.npz (global pCN, 64 chains).
# Writes reports/msm_precision_correction/{d4,d6}_64chains/ (figure, summary.json).  Takes a few minutes.
# Submit from the repo root:   sbatch cluster/slurm/msm_precision_correction.sbatch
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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH=$PWD:${PYTHONPATH:-}:$PWD/experiments

S=runs/msm_local_kle_2026-11
REF=$S/exp1_global/post/fields.npz
[ -f "$REF" ] || { echo "ERROR: missing reference $REF" >&2; exit 1; }

#        case  run folder               local modes  save every
CASES=( "d4    exp2_primal_raw          4            100"
        "d6    exp2_6_primal_raw_d6     6            50" )

for c in "${CASES[@]}"; do
    read -r tag run dim every <<< "$c"
    chains=$S/$run
    if [ ! -f "$chains/chains.npz" ]; then
        chains=$S/precision_correction/$tag
        echo "== $tag: $S/$run/chains.npz not found; re-sampling into $chains"
        python experiments/run_msm_chains.py --kind primal_raw --primal-dim "$dim" --chains 64 \
            --n-iter 100000 --adapt 10000 --save-every "$every" --sigma-rel 0.003 --data-seed 2026 \
            --seed0 7 --workers 64 --out "$chains"
    fi
    echo "== $tag: correcting $chains"
    python experiments/msm_precision_correction.py --chains "$chains" --primal-dim "$dim" \
        --save-every "$every" --burn 50000 --gn-points 8 --ref "$REF" --n-pressure 1000 \
        --out reports/msm_precision_correction/${tag}_64chains
done
echo "done.  Push back only the small files:"
echo "  git add reports/msm_precision_correction && git status --short   # no chains.npz (fields_corrected.npz is small: add it)"
