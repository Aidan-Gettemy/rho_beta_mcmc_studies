#!/bin/bash
# Example-2 MSM study, original precision, arms gb16 gb4 (same data).  Repo root: bash cluster/submit_ex2_extra_gb16_gb4.sh   (DRY=1 prints only)
# All arms start at once; the comparison runs after all arms succeed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
sub() { if [ -n "${DRY:-}" ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }
IDS=""
for a in ex2_gb16 ex2_gb4; do
    J=$(sub cluster/slurm/$a.sbatch); echo "$a: $J"; IDS="$IDS:$J"
done
C=$(sub --dependency=afterok$IDS cluster/slurm/ex2_compare_extra.sbatch); echo "ex2_compare_extra: $C"
