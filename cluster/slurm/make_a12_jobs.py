"""Write one sbatch script per arm of the redesigned A.12 studies (docs/grid_and_comparison_redesign.md) and
cluster/slurm/a12_submit_all.sh.  4 g1mig nodes are available on Ganymede 2: every job takes one whole node
(64 cores, one chain per core), so at most 4 run at once and Slurm queues the rest."""
import os

ROOT = "runs/a12_2026-12"
HEAD = """#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64            # one chain per core
#SBATCH --mem={mem}
#SBATCH --partition=g1mig             # override: sbatch --partition=cpu-preempt ...
#SBATCH --time={time}
#SBATCH -J a12_{name}
#SBATCH -o logs/a12_{name}-%j.out
#
# Redesigned A.12 ({study}), arm {name}: {desc}
# Pilot -> freeze -> production from new prior draws, early stop at max(2 x crossing, crossing + 50k).
# Submit from the repo root:   sbatch cluster/slurm/a12_{name}.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

set +u
module load miniconda/24.11.1 2>/dev/null || true
ENV=/home/arg210006/.conda/envs/gd24_numba
source activate "$ENV" || {{ eval "$(conda shell.bash hook)" && conda activate "$ENV"; }}
set -u
if [ "${{CONDA_PREFIX:-}}" != "$ENV" ]; then
    echo "ERROR: conda environment $ENV was not activated (python: $(command -v python))" >&2
    exit 1
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/numba_cache_$SLURM_JOB_ID
export PYTHONPATH=$PWD:${{PYTHONPATH:-}}:$PWD/experiments

OUT={out}
python experiments/run_a12.py --n {n} --kind {kind} --scan {scan} --chains 64 --workers 64 --max-iter {max_iter} --out "$OUT"
python experiments/run_a12_post.py --dir "$OUT"{ref}
"""

# name, study, n, kind, scan, max_iter, time, mem, description
ARMS = [
    ("grid-n32", "grid study", 32, "global", "all", 600000, "03:00:00", "64G", "global pCN on 32 x 32 (also arm G-all)"),
    ("grid-n64", "grid study", 64, "global", "all", 600000, "06:00:00", "96G", "global pCN on 64 x 64"),
    ("grid-n128", "grid study", 128, "global", "all", 600000, "16:00:00", "128G", "global pCN on 128 x 128"),
    ("G-one", "comparison", 32, "global", "coord", 4000000, "08:00:00", "96G",
     "global KLE, one coefficient at a time, one shared step size"),
    ("G-one64", "comparison", 32, "global", "coord64", 4000000, "08:00:00", "96G",
     "global KLE, one coefficient at a time, one step size per coefficient"),
]
for f, F in (("raw", "U"), ("proj", "P"), ("smooth", "A")):
    ARMS += [
        (f"{F}-all", "comparison", 32, f, "all", 600000, "03:00:00", "64G", f"{f} field, all coefficients at once"),
        (f"{F}-one", "comparison", 32, f, "coord", 4000000, "08:00:00", "128G" if f == "smooth" else "96G",
         f"{f} field, one coefficient at a time, one shared step size"),
        (f"{F}-one64", "comparison", 32, f, "coord64", 4000000, "08:00:00", "128G" if f == "smooth" else "96G",
         f"{f} field, one coefficient at a time, one step size per coefficient"),
        (f"{F}-sub1", "comparison", 32, f, "sub1", 1000000, "04:00:00", "64G",
         f"{f} field, one subdomain at a time, one shared step size"),
        (f"{F}-sub16", "comparison", 32, f, "sub16", 1000000, "04:00:00", "64G",
         f"{f} field, one subdomain at a time, one step size per subdomain"),
    ]

here = os.path.dirname(os.path.abspath(__file__))
names = []
for name, study, n, kind, scan, max_iter, time, mem, desc in ARMS:
    sub = "grid" if name.startswith("grid") else "compare"
    out = f"{ROOT}/{sub}/{name}"
    ref = "" if name == "grid-n32" or name.startswith("grid") else f" --ref {ROOT}/grid/grid-n32"
    open(os.path.join(here, f"a12_{name}.sbatch"), "w").write(HEAD.format(**locals()))
    names.append(name)
first = "grid-n32"
lines = ["#!/bin/bash", "# Submit every A.12 arm.  The comparison arms' post-processing needs grid-n32 (the G-all reference),",
         "# so they wait for it with --dependency=afterok.  Run from the repo root.",
         "#   cluster/slurm/a12_submit_all.sh          submits grid-n32 too",
         "#   cluster/slurm/a12_submit_all.sh <jobid>  grid-n32 is already job <jobid> (or finished: give its id anyway,",
         "#                                            or 'done' to submit without the dependency)",
         "# Partition: PART=cpu-preempt cluster/slurm/a12_submit_all.sh ...  (default g1mig).",
         "set -euo pipefail",
         "PART=${PART:-g1mig}",
         f"if [ $# -ge 1 ]; then J=$1; else J=$(sbatch --parsable --partition=$PART cluster/slurm/a12_{first}.sbatch); fi; echo \"{first}: $J\"",
         "DEP=\"--dependency=afterok:$J\"; [ \"$J\" = done ] && DEP=\"\""]
for name in names:
    if name == first:
        continue
    dep = "" if name.startswith("grid") else " $DEP"
    lines.append(f"echo \"{name}: $(sbatch --parsable --partition=$PART{dep} cluster/slurm/a12_{name}.sbatch)\"")
open(os.path.join(here, "a12_submit_all.sh"), "w").write("\n".join(lines) + "\n")
print(len(names), "jobs written")
