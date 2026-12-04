#!/bin/bash
# Submit the Example-2 MSM study (docs/ex2_msm_experiment.md).  Repo root: bash cluster/submit_ex2.sh   (DRY=1 prints only)
# The arms start after the pre-run checks succeed; the comparison runs after all arms succeed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
sub() { if [ -n "${DRY:-}" ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }
PRE=$(sub cluster/slurm/ex2_prerun.sbatch); echo "ex2_prerun: $PRE"
IDS=""
for a in ex2_ga ex2_g1 ex2_m2_a ex2_m4_a ex2_m2_1 ex2_m4_1 ex2_m2_s ex2_m4_s; do
    J=$(sub --dependency=afterok:$PRE cluster/slurm/$a.sbatch); echo "$a: $J"; IDS="$IDS:$J"
done
C=$(sub --dependency=afterok$IDS cluster/slurm/ex2_compare.sbatch); echo "ex2_compare: $C"
