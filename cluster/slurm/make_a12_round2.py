"""Round 2 of the A.12 runs (see LOG.md, 2026-12-22):
  * grid-n32, grid-n64: rerun from scratch with the lattice-free step-size freeze (round 1 froze off target:
    0.0202 at 29.5% and 0.0253 at 20.7%).  grid-n32 is also arm G-all.
  * one-subdomain arms at 39% acceptance, the optimum that experiment three measured for one-subdomain updates of
    MSM 4 x 4 (4 coefficients per block): U/P/A-sub1-t39, U/P/A-sub16-t39 (new folders; the 50% runs stay).
  * every other finished arm: resumed from its checkpoint with --stop-groups, so the run continues until all
    8-chain groups cross (at most 4 x the 64-chain crossing).  G-one (no 64-chain crossing in 4M) is left as is.
Every job re-runs the post-processing against the new grid-n32 fields.
Usage: python cluster/slurm/make_a12_round2.py ; PART=cpu-preempt cluster/slurm/a12_round2_submit.sh"""
import os
import re

here = os.path.dirname(os.path.abspath(__file__))
base = open(os.path.join(here, "a12_U-all.sbatch")).read()
head = base[:base.index("OUT=")]
ROOT = "runs/a12_2026-12"
REF = f" --ref {ROOT}/grid/grid-n32"

def job(name, desc, n, kind, scan, max_iter, time, mem, extra="", fresh=False, sub="compare", ref=True):
    h = re.sub(r"#SBATCH --time=\S+", f"#SBATCH --time={time}", head)
    h = re.sub(r"#SBATCH --mem=\S+", f"#SBATCH --mem={mem}", h)
    h = re.sub(r"#SBATCH -J \S+", f"#SBATCH -J a12r2_{name}", h)
    h = re.sub(r"#SBATCH -o \S+", f"#SBATCH -o logs/a12r2_{name}-%j.out", h)
    h = re.sub(r"# Redesigned A.12 .*\n", f"# A.12 round 2, {name}: {desc}\n", h)
    out = f"{ROOT}/{sub}/{name}"
    body = f"OUT={out}\n"
    if fresh:
        body += 'rm -rf "$OUT"                     # redone from scratch\n'
    body += (f"python experiments/run_a12.py --n {n} --kind {kind} --scan {scan} --chains 64 --workers 64 "
             f"--max-iter {max_iter} --stop-groups{extra} --out \"$OUT\"\n")
    body += f"python experiments/run_a12_post.py --dir \"$OUT\"{REF if ref else ''}\n"
    open(os.path.join(here, f"a12r2_{name}.sbatch"), "w").write(h + body)
    return name

grid, rest = [], []
grid.append(job("grid-n32", "rerun, lattice-free freeze (also G-all)", 32, "global", "all", 1500000, "06:00:00", "64G",
                fresh=True, sub="grid", ref=False))
grid.append(job("grid-n64", "rerun, lattice-free freeze", 64, "global", "all", 1500000, "12:00:00", "96G",
                fresh=True, sub="grid", ref=False))
# grid-n128: only if its round-1 step size froze off target (check its log); submit by hand, not in the submit script
job("grid-n128", "rerun, lattice-free freeze", 128, "global", "all", 1500000, "24:00:00", "128G",
    fresh=True, sub="grid", ref=False)
for f, F in (("raw", "U"), ("proj", "P"), ("smooth", "A")):
    for scan, sname in (("sub1", "shared step"), ("sub16", "step per subdomain")):
        rest.append(job(f"{F}-{scan}-t39", f"{f} field, one subdomain at a time, {sname}, target 39%", 32, f, scan,
                        2000000, "08:00:00", "64G", extra=" --target 0.39", fresh=True))
resume = ["G-one64"] + [f"{F}-{u}" for F in "UPA" for u in ("all", "one", "one64", "sub1", "sub16")]
for name in resume:
    kind = {"G": "global", "U": "raw", "P": "proj", "A": "smooth"}[name[0]]
    scan = {"all": "all", "one": "coord", "one64": "coord64", "sub1": "sub1", "sub16": "sub16"}[name.split("-")[1]]
    mx = 4000000 if "one" in name else 2000000
    mem = "128G" if name.startswith("A-one") else "96G"
    rest.append(job(name, "resume with --stop-groups (8-chain groups)", 32, kind, scan, mx, "12:00:00", mem))

lines = ["#!/bin/bash", "# A.12 round 2.  Everything that uses grid-n32 as its reference waits for it.", "set -euo pipefail",
         "PART=${PART:-g1mig}",
         f"J=$(sbatch --parsable --partition=$PART cluster/slurm/a12r2_grid-n32.sbatch); echo \"grid-n32: $J\"",
         f"echo \"grid-n64: $(sbatch --parsable --partition=$PART cluster/slurm/a12r2_grid-n64.sbatch)\""]
for name in rest:
    lines.append(f"echo \"{name}: $(sbatch --parsable --partition=$PART --dependency=afterok:$J cluster/slurm/a12r2_{name}.sbatch)\"")
open(os.path.join(here, "a12_round2_submit.sh"), "w").write("\n".join(lines) + "\n")
os.chmod(os.path.join(here, "a12_round2_submit.sh"), 0o755)
print(len(grid) + len(rest), "jobs")
