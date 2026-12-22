#!/bin/bash
# Submit every A.12 arm.  The comparison arms' post-processing needs grid-n32 (the G-all reference),
# so they wait for it with --dependency=afterok.  Run from the repo root.
set -euo pipefail
J=$(sbatch --parsable cluster/slurm/a12_grid-n32.sbatch); echo "grid-n32: $J"
echo "grid-n64: $(sbatch --parsable cluster/slurm/a12_grid-n64.sbatch)"
echo "grid-n128: $(sbatch --parsable cluster/slurm/a12_grid-n128.sbatch)"
echo "G-one: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_G-one.sbatch)"
echo "G-one64: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_G-one64.sbatch)"
echo "U-all: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_U-all.sbatch)"
echo "U-one: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_U-one.sbatch)"
echo "U-one64: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_U-one64.sbatch)"
echo "U-sub1: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_U-sub1.sbatch)"
echo "U-sub16: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_U-sub16.sbatch)"
echo "P-all: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_P-all.sbatch)"
echo "P-one: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_P-one.sbatch)"
echo "P-one64: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_P-one64.sbatch)"
echo "P-sub1: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_P-sub1.sbatch)"
echo "P-sub16: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_P-sub16.sbatch)"
echo "A-all: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_A-all.sbatch)"
echo "A-one: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_A-one.sbatch)"
echo "A-one64: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_A-one64.sbatch)"
echo "A-sub1: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_A-sub1.sbatch)"
echo "A-sub16: $(sbatch --parsable --dependency=afterok:$J cluster/slurm/a12_A-sub16.sbatch)"
