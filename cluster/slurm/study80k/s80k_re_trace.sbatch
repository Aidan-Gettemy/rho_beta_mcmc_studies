#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=h200
#SBATCH --time=01:00:00
#SBATCH -J glam-re-trace-s80k
#SBATCH -o logs/glam-re-trace-s80k-%j.out
#
# Per-iteration relative error of the concentration to the data (RE = ||c - data|| / ||data||, all cells and output times), taken from the
# trace the sampler wrote for every chain, and averaged over the 24 chains at each iteration: mean, median, 10/90 % quantiles, min, max.
# Writes tables/e6_glam_<tag>/re_trace.npz (about 1-2 MB per arm); reads only the traces (no coefficient arrays), CPU only.
#   sbatch cluster/slurm/study80k/s80k_re_trace.sbatch                 # all six arms
#   sbatch --export=ALL,TAGS="s80k_pcn s80k_glam1" cluster/slurm/study80k/s80k_re_trace.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
TAGS="${TAGS:-s80k_pcn s80k_glam1 s80k_glam1_best s80k_glamN s80k_glam1_mask s80k_glamN_mask}"
FLAGS=( --chains 24 --n-iter 100000 )
export BRHO_CONDA_ENV=/home/arg210006/.conda/envs/darcyMCMC
source cluster/env.sh
mkdir -p logs
echo "python: $(which python)   tags: $TAGS"
FAILED=()
for t in $TAGS; do
  echo "=== $t   $(date +%T)"
  python experiments/s80k_re_trace.py --exp-tag "$t" "${FLAGS[@]}" || FAILED+=("$t")
done
echo "failed arms: ${FAILED[*]:-none}"
[ ${#FAILED[@]} -eq 0 ]
