"""Rebuild every paper figure that its data allows; list the ones still waiting for cluster data.

    python reports/paper_figures/make_all.py
"""
import os
import subprocess
import sys

# Cap BLAS/OpenMP threads for every figure script (inherited by the subprocesses): unset, OpenBLAS starts one thread per core and fails on a
# login node's memory limit ("OpenBLAS error: Memory allocation still failed").
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SCRIPTS = [  # (script, paper figures it makes)
    ("reports/grid_figure_paper/fig_grid_paper.py", "Fig. 1"),
    ("reports/curve_figure_paper/fig_curve_paper.py", "Fig. 2"),
    ("reports/paper_figures/fig_psrf.py", "Fig. 3"),
    ("reports/paper_figures/fig_mpsrf.py", "Fig. 4"),
    ("reports/paper_figures/fig_e4_checks.py", "Figs. 5, 6"),
    ("reports/paper_figures/fig_field.py", "Fig. 7"),
    ("reports/paper_figures/fig_beta_curves.py", "Figs. 8, 9"),
    ("reports/paper_figures/fig_glam_traces.py", "Figs. 10, 11"),
    ("reports/paper_figures/fig_beta_methods.py", "Fig. 13 top"),
    ("reports/paper_figures/fig_beta_upgrade.py", "Fig. 13 bottom"),
    ("reports/paper_figures/fig_rho_beta.py", "Fig. 14"),
]


def main():
    missing = []
    for script, figs in SCRIPTS:
        print(f"== {figs}: {script}")
        r = subprocess.run([sys.executable, script], cwd=REPO, capture_output=True, text=True)
        lines = [ln for ln in (r.stdout + r.stderr).splitlines() if "timestamp seems very low" not in ln]
        print("\n".join("   " + ln for ln in lines))
        if r.returncode != 0:
            missing.append((figs, script))
    if missing:
        print("\nNOT built (data missing; see the message above each):")
        for figs, script in missing:
            print(f"  {figs:15s} {script}")
        sys.exit(1)
    print("\nall figures built")


if __name__ == "__main__":
    main()
