#!/usr/bin/env python3
"""Write the sbatch scripts and the manifest of the dd_end study (cells and frozen eps: experiments/dd_end_cells.py).

    python3 cluster/gen_dd_end_sbatch.py --stage 2                 # global references (cells a..f), truth 2026
    python3 cluster/gen_dd_end_sbatch.py --stage 3                 # MSM-basis global, DD primal and DD dual + pooled, ell 0.2 and 0.1
    python3 cluster/gen_dd_end_sbatch.py --stage 4                 # the same at ell 0.05
    python3 cluster/gen_dd_end_sbatch.py --stage 6 --truth 2027    # extra truth on the 4 x 4 column (ell 0.1 only)
    python3 cluster/gen_dd_end_sbatch.py --stage 7                 # noise sweep (ell 0.1, 4 x 4): eps x 0.5 and x 2
    python3 cluster/gen_dd_end_sbatch.py --stage 8                 # overlap test j-16-DD-H
    python3 cluster/gen_dd_end_sbatch.py --stage 8 --label i-16-DD-H   # the same overlap, pressure only (own job and submit script)

Every job is self-contained (all flags in the script, conda environment checked).  Official runs use 64 parallel chains per sampler
(per block for the DD).  Each run is the tune-then-restart protocol: a pilot with the step size adapted (target 25%, floor 1e-4,
window 500), then a restart from fresh prior draws with the step frozen; states saved at a per-problem thinning (SAVE_MIN, about 40000 states per run) and a per-problem burn-in; the MPSRF window starts at iteration 0 on log-spaced points.
Iteration counts and time limits (ITERS) are PROVISIONAL: set them from the timing of the stage-2 reference runs and extend any run
whose sup-MPSRF is above 1.2 (slow convergence is acceptable; report it).

Output folders: runs/msm_local_kle_2026-11/dd_end/l<ell>/<p|pf>/<label>_t<truth>[_e<factor>]/   (DD+ cells: the dual run, with the
pooled primal + dual post in post_pooled).  The manifest runs/msm_local_kle_2026-11/dd_end/manifest.csv lists every run.
Return only the small files (summary.json, post/): see docs/dd_end_runbook.md."""
import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
import dd_end_cells as C      # noqa: E402

ROOT = "runs/msm_local_kle_2026-11/dd_end"
CHAINS = 64
# PROVISIONAL, per (ell, data type): (pilot, restart for the global samplers, restart for the DD samplers, hours per run).  Pressure-only
# cells use the small calibrated eps (sd 0.5), where pCN mixes much more slowly, so they get longer chains.  Timings of the stage-2
# references (64 chains): 80 s / 540 s / 100 min for 300k / 500k / 1.5M iterations at ell 0.2 / 0.1 / 0.05.
ITERS = {(0.2, True): (20000, 300000, 200000, 1), (0.1, True): (30000, 500000, 300000, 2), (0.05, True): (50000, 1500000, 150000, 3),
         (0.2, False): (30000, 1000000, 600000, 1), (0.1, False): (50000, 1500000, 800000, 2), (0.05, False): (80000, 3000000, 200000, 4)}
# per-problem thinning and burn-in.  Saved states: one in SAVE iterations, at least SAVE_MIN[ell] and few enough that a run keeps about
# 40000 states.  Burn-in (iterations discarded before the posterior fields): a short one for the pressure + flux cells, 30% of the restart for the
# pressure-only cells (slow pCN).  The MPSRF window starts at iteration 0 on log-spaced points, so the convergence iteration is visible; the
# post reports whether the burn-in is at or beyond the iteration from which the curve stays below 1.2 and can be re-run with --burn.
SAVE_MIN = {0.2: 5, 0.1: 10, 0.05: 50}
# overlap runs at ell 0.05 (extended blocks of up to 32 x 32 cells, about 2 ms per block iteration, about 10 x the DD iterations to converge):
# (DD restart, hours)
DDH_OVERRIDE = {0.05: (300000, 6)}
BURN_FLUX = {0.2: 7000, 0.1: 25000, 0.05: 360000}      # measured in stage 2: stays-below-1.2 iterations 6.3k, 23k, 356k (global pCN, pressure + flux)


def save_every(cell, restart=None):
    """Thinning: at least SAVE_MIN, few enough that a run keeps about 40000 states, and a DIVISOR of the pilot and both restart lengths
    (the sampler allocates n_iter // save_every states but stores ceil(n_iter / save_every), so a non-divisor overflows by one)."""
    from math import gcd
    pilot, rg, rd, _ = ITERS[(cell["ell"], cell["flux"])]
    g = gcd(gcd(pilot, rg), rd)
    target = max(SAVE_MIN[cell["ell"]], -(-max(rg, rd) // 40000))
    return next(d for d in range(target, g + 1) if g % d == 0)


def burn_in(cell, restart):
    if cell["method"] == "ddH" and not cell["flux"]:   # pressure-only overlap i-16-DD-H: the same 30% burn-in as the pressure-only reference i-16-DD (240000 of 800000), for a like-for-like comparison
        return int(0.3 * restart)
    if cell["method"] in ("dd", "ddplus", "ddH"):   # DD converges in 10^2 - 10^4 iterations: never longer than 20% of its (short) restart; --auto-burn extends it if needed
        return min(BURN_FLUX[cell["ell"]], int(0.2 * restart)) if cell["flux"] else int(0.2 * restart)
    return BURN_FLUX[cell["ell"]] if cell["flux"] else int(0.3 * restart)


HEADER = """#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64            # one worker process per (subdomain, chain) task, 64 at a time
#SBATCH --mem=64G
#SBATCH --partition=g1mig
#SBATCH --time={time}
#SBATCH -J {tag}
#SBATCH -o logs/{tag}-%j.out
#
# dd_end study, stage {stage}: {desc}
# Cells (labels of the sheet): {labels}.  Truth seed {truth}.  eps frozen per ell (experiments/dd_end_cells.py).
# {chains} chains per sampler; pilot with the step adapted, then a restart with the step frozen; PROVISIONAL iteration counts
# (pilot {pilot}, restart {restart_g} global / {restart_d} DD): extend any run with sup-MPSRF above 1.2 before reading it.
# Submit from the repo root:   sbatch cluster/slurm/{tag}.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# ---- conda environment (explicit, checked) -------------------------------------------------
set +u
module load miniconda/24.11.1 2>/dev/null || true
ENV=/home/arg210006/.conda/envs/gd24_numba
source activate "$ENV" || {{ eval "$(conda shell.bash hook)" && conda activate "$ENV"; }}
set -u
if [ "${{CONDA_PREFIX:-}}" != "$ENV" ]; then
    echo "ERROR: conda environment $ENV was not activated (python: $(command -v python))" >&2
    exit 1
fi
echo "python: $(command -v python)"; python -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"

# ---- one thread per process; compiled-kernel cache in node-local scratch ------------------------
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/numba_cache_$SLURM_JOB_ID
export PYTHONPATH=$PWD:${{PYTHONPATH:-}}:$PWD/experiments
python tests/run_tests.py test_msm_dd
"""

RUN = """
# ---- {label}: {what}
OUT={out}
python experiments/{script} {flags} \\
    --chains {chains} --workers 64 --save-every {save} --n-iter {pilot} --adapt {pilot} --burn {half} --s0 0.2 --s-min 0.0001 --adapt-every 500 --seed0 7 \\
    --out "${{OUT}}_pilot"
python experiments/{script} {flags} \\
    --chains {chains} --workers 64 --save-every {save} --n-iter {restart} --adapt 0 --burn {burn} --step-from "${{OUT}}_pilot" --init-scale 1.0 --seed0 1007 \\
    --out "$OUT"
"""
POST_MSM = "python experiments/run_msm_post.py --dir \"$OUT\" --n-fields 2000 --mpsrf-start 0 --mpsrf-log --auto-burn --seed 11\n"
POST_DD = ("python experiments/run_dd_post.py --dirs {dirs} --out \"{outpost}\" --n-fields 2000 --mpsrf-start 0 --mpsrf-log --auto-burn "
           "--seed 11 --ref {ref}\n")


def sweep_mult(method, factor):
    """Iteration multiplier of the noise sweep: global pCN needs about 1/factor^2 times the iterations (step size scales with the posterior
    width), DD about half that.  Capped at 4; eps x 2 keeps the base counts."""
    if factor >= 1.0:
        return 1
    return 4 if method in ("pcn", "msm") else 2


def run_dir(cell, truth, factor=1.0):
    p = "pf" if cell["flux"] else "p"
    tag = f"{cell['label']}_t{truth}" + (f"_e{factor:g}" if factor != 1.0 else "")
    return f"{ROOT}/l{cell['ell']}/{p}/{tag}"


def global_ref(cell, truth, factor=1.0):
    g = [c for c in C.cells() if c["ell"] == cell["ell"] and c["flux"] == cell["flux"] and c["method"] == "pcn"][0]
    return run_dir(g, truth, factor) + "/post/post_summary.json"


def block(cell, truth, factor=1.0, dual_primal_out=None):
    """Shell text of one run (pilot, restart, post) for a cell."""
    pilot, rg, rd, _ = ITERS[(cell["ell"], cell["flux"])]
    script, flags = C.flags(cell, truth_seed=truth, eps_factor=factor)
    m = cell["method"]
    if m == "ddH" and cell["ell"] in DDH_OVERRIDE:
        rd = DDH_OVERRIDE[cell["ell"]][0]
    mult = sweep_mult(m, factor)                      # noise sweep: eps x 0.5 narrows the posterior, so pCN needs more iterations
    rg, rd = rg * mult, rd * mult
    out = run_dir(cell, truth, factor)
    txt = RUN.format(label=cell["label"], what={"pcn": "global pCN reference", "msm": "global pCN in the MSM basis", "dd": "DD, primal blocks",
                                                 "ddplus": "DD, dual blocks (+ pooled with the primal run)", "ddH": "DD, primal blocks with overlap"}[m],
                     out=out, script=script, flags=flags, chains=CHAINS, pilot=pilot, half=pilot // 2,
                     restart=rg if m in ("pcn", "msm") else rd, save=save_every(cell),
                     burn=burn_in(cell, rg if m in ("pcn", "msm") else rd) * (mult if (m in ("pcn", "msm") and cell["flux"]) else 1))   # flux: fixed burn scaled; pressure only: already 30% of the scaled restart
    if m in ("pcn", "msm"):
        return txt + POST_MSM
    ref = global_ref(cell, truth, factor)
    if m == "ddplus":
        prim = dict(cell, method="dd", label=C.label(cell["ell"], cell["flux"], "dd", cell["nb"]))
        pdir = run_dir(prim, truth, factor)
        return (txt + POST_DD.format(dirs='"$OUT"', outpost="$OUT/post", ref=ref)
                + POST_DD.format(dirs=f'"{pdir}" "$OUT"', outpost="$OUT/post_pooled", ref=ref))
    return txt + POST_DD.format(dirs='"$OUT"', outpost="$OUT/post", ref=ref)


def select(stage, truth):
    cs = C.cells()
    if stage == 2:
        return [c for c in cs if c["method"] == "pcn"]
    if stage == 3:
        return [c for c in cs if c["method"] in ("msm", "dd", "ddplus") and c["ell"] in (0.2, 0.1)]
    if stage == 4:
        return [c for c in cs if c["method"] in ("msm", "dd", "ddplus") and c["ell"] == 0.05]
    if stage == 6:      # extra truths: the 4 x 4 column at ell 0.1 only (decided 2026-11-17)
        return [c for c in cs if c["ell"] == 0.1 and c["method"] != "ddH" and (c["method"] == "pcn" or c["nb"] == 4)]
    if stage == 7:      # noise sweep: ell 0.1, 4 x 4: pCN, DD, DD with dual and pooling
        return [c for c in cs if c["ell"] == 0.1 and c["method"] in ("pcn", "dd", "ddplus") and (c["method"] == "pcn" or c["nb"] == 4)]
    if stage == 8:      # the flux overlap runs; the pressure-only overlap i-16-DD-H is generated on its own with --label
        return [c for c in cs if c["method"] == "ddH" and c["flux"]]
    raise SystemExit("stage must be 2, 3, 4, 6, 7 or 8 (stage 5, dual and pooled, is part of stages 3 and 4)")


def groups(stage, cells):
    """One job per (ell, data, blocks) family; ell 0.05 and the pCN references get one job per run (long runs)."""
    out = {}
    for c in cells:
        if c["method"] in ("pcn", "ddH") or (c["ell"] == 0.05 and c["method"] == "msm"):
            key = (c["label"],)
        elif c["ell"] == 0.05:                       # DD primal + dual + pooled of one (data, blocks) family in one job (no duplicate primal run)
            key = (c["ell"], c["flux"], c["nb"], "dd")
        else:
            key = (c["ell"], c["flux"], c["nb"])
        out.setdefault(key, []).append(c)
    return list(out.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--truth", type=int, default=C.DATA_SEED)
    ap.add_argument("--label", default=None, help="only this cell (e.g. i-16-DD-H); the submit script is then cluster/submit_dd_end_s<N>_<label>_t<truth>.sh, so it never replaces the stage's own submit script")
    ap.add_argument("--ell", type=float, default=None, help="only the cells of this correlation length (e.g. the ell 0.05 overlap extension of stage 8)")
    a = ap.parse_args()
    cells = select(a.stage, a.truth)
    if a.label:
        cells = [c for c in C.cells() if c["label"] == a.label]
        if not cells:
            raise SystemExit(f"no cell with label {a.label}")
    if a.ell is not None:
        cells = [c for c in cells if c["ell"] == a.ell]
    factors = (0.5, 2.0) if a.stage == 7 else (1.0,)
    if a.stage == 6 and a.truth == C.DATA_SEED:
        raise SystemExit("stage 6 needs the extra truth seeds: --truth 2027 and --truth 2028")
    os.makedirs("cluster/slurm", exist_ok=True)
    names, rows = [], []
    for g in groups(a.stage, cells):
        for f in factors:
            ell = g[0]["ell"]
            pilot, rg, rd, hours = ITERS[(ell, g[0]["flux"])]
            if g[0]["method"] == "ddH" and ell in DDH_OVERRIDE:
                rd, hours = DDH_OVERRIDE[ell]
            suffix = f"_e{f:g}" if f != 1.0 else ""
            tag = f"dd_end_s{a.stage}_t{a.truth}_" + ("_".join(sorted({c["label"] for c in g})) if len(g) == 1 else
                                                    f"l{ell}_{'pf' if g[0]['flux'] else 'p'}_b{g[0]['nb']}") + suffix
            tag = tag.replace("+", "plus")
            # a DD+ cell needs its primal run (pooled estimate): add the primal DD cell of the same family when missing
            have = {c["label"] for c in g}
            extra = [dict(c, method="dd", label=C.label(c["ell"], c["flux"], "dd", c["nb"])) for c in g
                     if c["method"] == "ddplus" and C.label(c["ell"], c["flux"], "dd", c["nb"]) not in have]
            order = {"pcn": 0, "msm": 1, "dd": 2, "ddplus": 3, "ddH": 4}
            run_cells = sorted(g + extra, key=lambda c: order[c["method"]])
            time = hours * len(run_cells) * (2 if (ell == 0.05 and g[0]['method'] != 'msm' and g[0]['nb'] == 2) else 1.5 if (ell == 0.05 and g[0]['method'] == 'msm') else 1)   # 2 x 2 blocks of 32 x 32 cells: slowest per iteration
            time *= max(sweep_mult(c["method"], f) for c in run_cells)
            time = f"{min(int(round(time)), 48):02d}:00:00"
            txt = HEADER.format(time=time, tag=tag, stage=a.stage, truth=a.truth, chains=CHAINS, pilot=pilot, restart_g=rg, restart_d=rd,
                                desc=("noise sweep, eps x " + f"{f:g}") if f != 1.0 else {2: "global pCN references", 3: "MSM-basis global, DD primal, DD dual + pooled (ell 0.2, 0.1)",
                                                                                        4: "MSM-basis global, DD primal, DD dual + pooled (ell 0.05)", 6: "extra truth on the 4 x 4 column",
                                                                                        7: "noise sweep", 8: "overlap test"}[a.stage],
                                labels=", ".join(c["label"] for c in run_cells))
            for c in run_cells:
                txt += block(c, a.truth, f)
                rows.append([c["label"], c["ell"], c["flux"], c["method"], c["nb"], a.truth, f, run_dir(c, a.truth, f), tag, "planned"])
            open(f"cluster/slurm/{tag}.sbatch", "w").write(txt)
            names.append(tag)
    sub = f"cluster/submit_dd_end_s{a.stage}{'_' + a.label if a.label else ''}_t{a.truth}.sh"
    body = ""
    if a.stage == 7:      # the DD post-processing reads the global run of the same data type and eps: submit the DD job after it
        glob = {}
        for n in names:
            m = re.match(rf"dd_end_s7_t{a.truth}_([cd])(_e[\d.]+)$", n)
            if m:
                glob[("p" if m.group(1) == "c" else "pf", m.group(2))] = n
        for n in names:
            if n in glob.values():
                body += f"J_{re.sub(r'[^A-Za-z0-9_]', '_', n)}=$(sbatch --parsable cluster/slurm/{n}.sbatch)\n"
        for n in names:
            if n not in glob.values():
                m = re.search(r"_l0\.1_(pf|p)_b4(_e[\d.]+)$", n)
                dep = glob[(m.group(1), m.group(2))]
                body += f"sbatch --dependency=afterok:$J_{re.sub(r'[^A-Za-z0-9_]', '_', dep)} cluster/slurm/{n}.sbatch\n"
    else:
        body = "".join(f"sbatch cluster/slurm/{n}.sbatch\n" for n in names)
    open(sub, "w").write("#!/bin/bash\n# submit the dd_end stage %d jobs (run from the repo root)\nset -euo pipefail\n" % a.stage + body)
    os.makedirs(ROOT, exist_ok=True)
    mpath = f"{ROOT}/manifest.csv"
    old = list(csv.reader(open(mpath))) if os.path.exists(mpath) else []
    keep = [r for r in old[1:] if r[7] not in {x[7] for x in rows}]
    with open(mpath, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "ell", "flux", "method", "blocks", "truth", "eps_factor", "dir", "job", "status"])
        w.writerows(keep + rows)
    print(f"{len(names)} jobs, {len(rows)} runs; submit with: bash {sub}")
    print("\n".join(names))


if __name__ == "__main__":
    main()
