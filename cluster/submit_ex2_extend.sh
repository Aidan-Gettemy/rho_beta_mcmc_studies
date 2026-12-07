#!/bin/bash
# Extend every arm of the Example-2 MSM study (docs/ex2_msm_experiment.md) to a larger total N_ITER and resubmit.
#
#   bash cluster/submit_ex2_extend.sh 1000000                  all eight arms
#   bash cluster/submit_ex2_extend.sh 5000000 g1 m2_1 m4_1     only the arms named (here: one at a time)
#   STUDY=p0_25 bash cluster/submit_ex2_extend.sh 1000000 m2_s    an arm of the wider-likelihood study (folder
#                                                                runs/ex2_msm_2026-12_p0_25, scripts ex2p0_25_<arm>)
#   (repo root; DRY=1 writes the copies and prints the sbatch commands, no submit)
#
# For each arm it copies cluster/slurm/ex2_<arm>.sbatch AS IT IS NOW in this clone (so cluster-specific edits such as
# partition, --requeue and the conda environment carry over) to cluster/slurm/ex2_<arm>_n<N_ITER>.sbatch, changing
# only the N_ITER line, the job name, and two settings that scale with N_ITER: the time limit (60 min + 20 min per
# million iterations; ~1 ms per iteration per chain observed on Ganymede2) and the field stride of the posterior fields
# (500 per million iterations, so post-processing keeps ~127k field samples and stays within memory).  Each copy reruns the same chain command: the warm-up is skipped (beta.json is
# kept), every chain continues from its checkpoint to N_ITER, then post-processing runs on the full run.  The
# comparison job runs after all arms succeed.  The settings are checked against each arm's manifest.json.
set -euo pipefail
N="${1:?usage: bash cluster/submit_ex2_extend.sh <total N_ITER, e.g. 1000000> [arm ...]}"
shift
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=(ga g1 m2_a m4_a m2_1 m4_1 m2_s m4_s)
STUDY="${STUDY:-}"
if [ -n "$STUDY" ]; then P="ex2${STUDY}"; ROOT=runs/ex2_msm_2026-12_$STUDY; CMP=cluster/slurm/ex2${STUDY}_compare.sbatch
else P="ex2"; ROOT=runs/ex2_msm_2026-12; CMP=cluster/slurm/ex2_compare.sbatch; fi
[[ "$N" =~ ^[0-9]+$ ]] || { echo "N_ITER must be an integer: $N" >&2; exit 1; }
(( N % 20000 == 0 )) || { echo "N_ITER must be a multiple of 20000 (the segment length): $N" >&2; exit 1; }
cd "$(dirname "$0")/.."
mkdir -p logs
MIN=$(( 60 + (N * 20 + 999999) / 1000000 ))
TIME=$(printf "%02d:%02d:00" $((MIN / 60)) $((MIN % 60)))
STRIDE=$(( N > 1000000 ? (N / 1000000) * 500 : 500 ))
echo "N_ITER=$N  time limit $TIME  field stride $STRIDE  arms: ${ARMS[*]}"
sub() { if [ -n "${DRY:-}" ]; then echo "sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }
IDS=""
for arm in "${ARMS[@]}"; do
    case " ga g1 m2_a m4_a m2_1 m4_1 m2_s m4_s gb16 gb4 " in *" $arm "*) ;; *) echo "unknown arm: $arm" >&2; exit 1;; esac
    src=cluster/slurm/${P}_$arm.sbatch
    dst=cluster/slurm/${P}_${arm}_n$N.sbatch
    [ -f "$src" ] || { echo "missing $src" >&2; exit 1; }
    grep -q '^N_ITER=' "$src" || { echo "$src has no N_ITER= line" >&2; exit 1; }
    if [ -d "$ROOT/$arm/chains" ]; then :; else
        echo "WARNING: $ROOT/$arm/chains not found: this arm would start from scratch" >&2; fi
    sed -e "s/^N_ITER=.*/N_ITER=$N/" -e "s/^#SBATCH --time=.*/#SBATCH --time=$TIME/" \
        -e "s/--field-stride [0-9]*/--field-stride $STRIDE/" -e "s/^#SBATCH -J ${P}_$arm\$/#SBATCH -J ${P}_${arm}_n$N/" \
        -e "s#logs/${P}_$arm-%j.out#logs/${P}_${arm}_n$N-%j.out#" "$src" > "$dst"
    J=$(sub "$dst"); echo "${P}_${arm}_n$N: $J"; IDS="$IDS:$J"
done
C=$(sub --dependency=afterok$IDS "$CMP"); echo "$(basename "$CMP" .sbatch): $C"
