# Example-2 study: global pCN against projected multiscale sampling (MSM)

Status: **design agreed with Aidan on 2026-12-03 (all-at-once MSM arms m2_a, m4_a added the same day); code and pre-run checks done; first runs (200k iterations) not yet submitted.**
Code: `brho/msmex2.py`, `experiments/{run_ex2_chains,run_ex2_post,run_ex2_compare,ex2_prerun}.py`,
`cluster/gen_ex2_sbatch.py` → `cluster/slurm/ex2_*.sbatch`, `cluster/submit_ex2.sh`; tests `tests/test_msmex2.py`.

## Question

On Example 2 of Ali, Al-Mamun, Pereira & Rahunanthan (JCP 497, 2024), with an anisotropic prior on 32×32 cells, how
do single-level global pCN and projected MSM (2×2 and 4×4 subdomains, one coefficient or one subdomain at a time)
compare in forward solves to convergence and in the posterior they produce?

## Problem (changes from the paper in bold)

| item | value |
|---|---|
| domain, grid | unit square, 32 × 32 cells |
| PDE, BCs | ∇·(κ∇p) = 0; p = 1 left, p = 0 right, no flow top and bottom |
| forward solver | cell-centred FV, **banded Cholesky** (`Permeameter(solver="banded")`, new: 0.31 ms per solve against 1.26 ms for SuperLU, same pressures to 1e-14) |
| prior | log κ = Tθ, θ ~ N(0, I₆₄); squared-exponential kernel, σ² = 1, L_x = 0.2, L_y = 0.06 |
| global KLE | **repo Nyström KLE, canonical basis, Gauss–Legendre 48 × 48, r = 64 (r_max)**; energy 97.80% (paper's discrete KLE: 97.87%); λ₆₄/λ₆₅ = 1.08, no tie at the cut; eigenvalues agree with NQ = 32 to 5e-5 |
| MSM field | **projection onto the global KLE**: zero-extended local modes E, θ = Bc, B = T⁺E (`msmpaper` "proj"); **not** the paper's interface averaging, **not** whitened |
| local KLEs | 2×2: 16 modes per subdomain (95.8% local energy); 4×4: 4 modes (89.6%); p = 64 in both; no ties at the cut |
| data | pressure at the 512 checkerboard cells |
| truth | **θ* = default_rng(2029).standard_normal(64)** (inside the global KLE span) |
| noise | **relative**, the next 512 normals of the same stream: σ_p = ε‖p*_obs‖/√512, **ε = 0.001** |
| likelihood | **relative error**, Φ = ‖d − Op‖² / (2ε²‖d‖²); Φ(θ*) = 0.50, relative error at the truth = 0.0010 |
| two-stage filter, upscaling | **dropped** |

## Arms

One forward solve per iteration, pCN with likelihood-only acceptance, cyclic scan, **one step size β per arm** (a
per-group β would be a different algorithm).

| arm | state | update per iteration | one sweep | target AR |
|---|---|---|---|---|
| ga | global θ (64) | all 64 | 1 iteration | 25% (also the reference posterior) |
| g1 | global θ | one entry, eigenvalue order | 64 | 50% |
| m2_1 | local c, 2×2 (4 × 16) | one coefficient, subdomain-major, eigenvalue order inside | 64 | 50% |
| m4_1 | local c, 4×4 (16 × 4) | one coefficient, same order | 64 | 50% |
| m2_s | local c, 2×2 | the 16 coefficients of one subdomain | 4 | 50% |
| m4_s | local c, 4×4 | the 4 coefficients of one subdomain | 16 | 50% |
| m2_a | local c, 2×2 | all 64 coefficients | 1 | 25% |
| m4_a | local c, 4×4 | all 64 coefficients | 1 | 25% |

Fair comparisons (same target posterior): ga / g1 (global), m2_a / m2_1 / m2_s (2×2), m4_a / m4_1 / m4_s (4×4).
Across these groups the targets differ (prior N(0, I) against N(0, BBᵀ) of rank 57 or 51), so MSM against global is
read as a comparison of orderings (does one-at-a-time beat all-at-once in each parameterization?), with the
parameterization's cost (variance deficit, bias against the ga reference) reported next to it. In both partitions
c has 64 entries (B is 64 × 64); B maps 7 (2×2) or 13 (4×4) combinations of c to zero, which the likelihood never sees.

## Protocol

1. **Warm-up** (20,000 iterations, 64 chains from prior draws, seeds `[7, chain, 0]`): `StepAdapter` (×1.12 every
   max(100, groups) proposals) steers the single β toward the target.
2. **Freeze**: β = median over chains of each chain's geometric-mean step over the last 30% of the warm-up (`beta.json`).
3. **Production**: fresh prior draws (seeds `[7, chain, 1]`, the same in every arm), β frozen, **200,000 iterations**
   per chain first. θ (and c for MSM arms) is saved every 50 iterations, Φ, relative error and acceptance every iteration.
4. **Extension**: every chain is checkpointed (state, Φ, RNG state) every 20,000 iterations. Rerunning with a larger
   `--n-iter` skips the warm-up and continues each chain; the result equals a straight run
   (`test_chain_extension_is_bit_identical`). The run's defining settings are checked against `manifest.json`.
   In the sbatch scripts: copy the arm's script, raise `N_ITER`, submit.
5. Burn-in: **10,000 iterations** (agreed 2026-12-03) for the relative-error posterior, the posterior fields and the
   samples (`--tail-start 10000`). The MPSRF is computed from iteration 0 regardless (group convention).

Cost unit for comparisons: forward solves (= iterations).

## Outputs (per arm, `runs/ex2_msm_2026-12/<arm>/post/`; comparison in `.../compare/`)

| output | file |
|---|---|
| posterior of the relative error ‖d − Op‖/‖d‖ after burn-in (histogram, quantiles) and its traces | `relerr.png`, `post_summary.json` |
| acceptance rate: 500-iteration blocks, per chain, per scan group | `acceptance.png` |
| posterior samples of log κ after burn-in from three chains, next to the truth | `samples.png` |
| θ₁, θ₂ traces (8 chains, truth dashed) | `traces.png` |
| strided posterior pointwise mean and sd of log κ and pressure (every 500th iteration after burn-in, all chains), with the truth | `fields.png`, `fields.npz` |
| MPSRF and max PSRF curves: native state (θ or c), and range coordinates V₊ᵀθ for MSM arms | `mpsrf_*.png`, `curves.npz` |
| all arms: MPSRF against forward solves, relative-error densities, field panels, summary table | `compare/` |

MPSRF/PSRF: group convention (`brho/mpsrf.py`), window from iteration 0 of the production run growing to the end,
every 2nd saved sample, 150 log-spaced curve points, none ignored, no burn-in; reported: final value, first iteration
below 1.2, iteration from which it stays below 1.2. The full text is written into every `post_summary.json`.

## Pre-run checks (`runs/ex2_msm_2026-12/prerun/`, run on 2026-12-03)

| check | 2×2 | 4×4 |
|---|---|---|
| rank of Σ_ms = BBᵀ (τ = 1e-10) | **57 of 64** | **51 of 64** |
| nonzero eigenvalues of Σ_ms | 0.38 – 2.38 | 0.30 – 3.12 |
| tr(BBᵀ)/64 | 0.962 | 0.960 |
| pointwise prior variance of the projected field / global (min, mean, max) | 0.34, 0.91, 1.17 | 0.35, 0.73, 1.37 |
| part of θ* outside the range of B (‖V₀ᵀθ*‖/‖θ*‖) | **35%** | **45%** |
| relative error of θ* projected onto the range of B | 0.013 | 0.017 |

**Consequence:** the MSM arms sample a prior N(0, BBᵀ) that has zero variance along 7 (2×2) or 13 (4×4) directions of
the global KLE, and 35–45% of the truth's norm lies along those directions. The MSM posteriors therefore cannot
centre on θ*, and their misfit may not reach the noise level. Kept by decision (no whitening); to be reported.

Prior test (likelihood off, 5,000 sweeps × 4 chains, step 0.9): every arm's sample covariance of θ matches its target
(I or BBᵀ) to a Frobenius error of 0.054–0.069, against 0.046–0.058 for the same number of exact draws.

## Pilot (here, 4 chains, 20k warm-up + 40k production; not a result)

The warm-up reached its target in every arm (last 30%: 26% for ga, 50–51% otherwise); β: ga 0.017, g1 0.22,
m2_1 0.24, m4_1 0.25, m2_s 0.022, m4_s 0.060. One iteration costs about 0.36 ms (≈ 75 s per 200k-iteration chain).
No arm is near MPSRF 1.2 at 40k with 4 chains. The pipeline (extension from 20k to 40k, post, compare) ran end to end.

## Running (Juno login node, from the repo root, on branch `ex2-msm-study` or after it is merged)

    bash cluster/submit_ex2.sh          # pre-run checks -> 8 arms (after the checks pass) -> comparison (after all arms)
    DRY=1 bash cluster/submit_ex2.sh    # print the sbatch commands only

Extending every arm (chains continue from their checkpoints; warm-up not repeated), e.g. to 1M iterations:

    bash cluster/submit_ex2_extend.sh 1000000   # writes cluster/slurm/ex2_<arm>_n1000000.sbatch from the current scripts, submits them, then the comparison
    bash cluster/submit_ex2_extend.sh 5000000 g1 m2_1 m4_1   # only the named arms (time limit and field stride scale with N_ITER)

Returning the results (raw chains stay on the cluster):

    git checkout -b results-ex2-msm
    bash cluster/return_ex2.sh --dry-run    # list what would be staged
    bash cluster/return_ex2.sh              # stage prerun/, compare/, each arm's json files and post/
    git commit -m "results: ex2 MSM study, 200k" && git push -u origin results-ex2-msm
