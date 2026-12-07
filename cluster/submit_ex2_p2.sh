#!/bin/bash
# Example-2 MSM study, Likelihood precision x2. arms ga g1 m2_a m4_a m2_1 m4_1 m2_s m4_s gb16 gb4 (same data).  Repo root: bash cluster/submit_ex2_p2.sh   (DRY=1 prints only)
# All arms start at once; the comparison runs after all arms succeed.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
sub() { if [ -n "${DRY:-}" ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }
IDS=""
for a in ex2p2_ga ex2p2_g1 ex2p2_m2_a ex2p2_m4_a ex2p2_m2_1 ex2p2_m4_1 ex2p2_m2_s ex2p2_m4_s ex2p2_gb16 ex2p2_gb4; do
    J=$(sub cluster/slurm/$a.sbatch); echo "$a: $J"; IDS="$IDS:$J"
done
C=$(sub --dependency=afterok$IDS cluster/slurm/ex2p2_compare.sbatch); echo "ex2p2_compare: $C"
