#!/bin/bash
# Extend every arm of the Example-2 MSM study (docs/ex2_msm_experiment.md) to a larger total N_ITER and resubmit.
#
#   bash cluster/submit_ex2_extend.sh 1000000            (repo root; DRY=1 writes the copies and prints, no submit)
#
# For each arm it copies cluster/slurm/ex2_<arm>.sbatch AS IT IS NOW in this clone (so cluster-specific edits such as
# partition, --requeue and the conda environment carry over) to cluster/slurm/ex2_<arm>_n<N_ITER>.sbatch, changing
# only the N_ITER line and the job name.  Each copy reruns the same chain command: the warm-up is skipped (beta.json is
# kept), every chain continues from its checkpoint to N_ITER, then post-processing runs on the full run.  The
# comparison job runs after all arms succeed.  The settings are checked against each arm's manifest.json.
set -euo pipefail
N="${1:?usage: bash cluster/submit_ex2_extend.sh <total N_ITER, e.g. 1000000>}"
[[ "$N" =~ ^[0-9]+$ ]] || { echo "N_ITER must be an integer: $N" >&2; exit 1; }
(( N % 20000 == 0 )) || { echo "N_ITER must be a multiple of 20000 (the segment length): $N" >&2; exit 1; }
cd "$(dirname "$0")/.."
mkdir -p logs
ROOT=runs/ex2_msm_2026-12
sub() { if [ -n "${DRY:-}" ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }
IDS=""
for arm in ga g1 m2_a m4_a m2_1 m4_1 m2_s m4_s; do
    src=cluster/slurm/ex2_$arm.sbatch
    dst=cluster/slurm/ex2_${arm}_n$N.sbatch
    [ -f "$src" ] || { echo "missing $src" >&2; exit 1; }
    grep -q '^N_ITER=' "$src" || { echo "$src has no N_ITER= line" >&2; exit 1; }
    if [ -f "$ROOT/$arm/state.npz" ] || [ -d "$ROOT/$arm/chains" ]; then :; else
        echo "WARNING: $ROOT/$arm/chains not found: this arm would start from scratch" >&2; fi
    sed -e "s/^N_ITER=.*/N_ITER=$N/" -e "s/^#SBATCH -J ex2_$arm\$/#SBATCH -J ex2_${arm}_n$N/" \
        -e "s#logs/ex2_$arm-%j.out#logs/ex2_${arm}_n$N-%j.out#" "$src" > "$dst"
    J=$(sub "$dst"); echo "ex2_${arm}_n$N: $J"; IDS="$IDS:$J"
done
C=$(sub --dependency=afterok$IDS cluster/slurm/ex2_compare.sbatch); echo "ex2_compare: $C"
