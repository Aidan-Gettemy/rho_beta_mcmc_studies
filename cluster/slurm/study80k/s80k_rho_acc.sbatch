#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -J glam-rho-acc-s80k
#SBATCH -o logs/glam-rho-acc-s80k-%j.out
#
# Acceptance rate and median rho over the tail (40000 -> 80000 and 40000 -> 100000) of every arm; reads traces and w only, CPU only.
# Writes tables/e6_glam_<tag>/rho_acc.json (a few kB per arm).
#   sbatch cluster/slurm/study80k/s80k_rho_acc.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
TAGS="${TAGS:-s80k_pcn s80k_glam1 s80k_glam1_best s80k_glamN}"
export BRHO_CONDA_ENV=/home/arg210006/.conda/envs/darcyMCMC
source cluster/env.sh
mkdir -p logs
FAILED=()
for t in $TAGS; do
  echo "=== $t   $(date +%T)"
  python experiments/s80k_rho_acc.py --exp-tag "$t" --chains 24 || FAILED+=("$t")
done
echo "failed arms: ${FAILED[*]:-none}"
[ ${#FAILED[@]} -eq 0 ]
