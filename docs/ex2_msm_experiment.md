# Example-2 study: global pCN against projected multiscale sampling (MSM)

Status: **complete (2026-12-04).** Design agreed 2026-12-03; 64 chains per arm; runs to 200k, then 1M (all arms), then 5M (one-at-a-time arms) on Ganymede2. Results: section "Results" below; files in `runs/ex2_msm_2026-12/` (PRs #293, #295, #298). Only m2_1 has not converged (MPSRF 1.30 at 5M).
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

## Results (64 chains per arm; burn-in 10k for the posterior summaries; MPSRF from iteration 0)

**Answer.** In every parameterization the ranking is the same: all coefficients at once < one subdomain at a time
<< one coefficient at a time. One coefficient at a time costs 12-20+ times the forward solves of all at once. MSM
needs fewer solves than global pCN for the same kind of update, except 2×2 one-at-a-time, but it samples a narrower
posterior (projected prior, rank 57 or 51) than the global reference.

### Convergence: forward solves per chain until MPSRF stays below 1.2

| target | all at once (25% AR) | one subdomain (50%) | one coefficient (50%) | one coefficient ÷ all at once |
|---|---|---|---|---|
| global θ (64) | ga: 319k (MPSRF 1.06 at 1M) | — | g1: 4.36M (1.16 at 5M) | 13.7× |
| MSM 2×2, rank 57 | m2_a: 254k (1.05 at 1M) | m2_s: 424k (1.10 at 1M) | m2_1: not by 5M (1.30 at 5M) | > 20× |
| MSM 4×4, rank 51 | m4_a: 202k (1.04 at 1M) | m4_s: 301k (1.06 at 1M) | m4_1: 2.37M (1.06 at 5M) | 11.7× |

MSM arms: range coordinates V₊ᵀθ (the native local coefficients c give the same picture: 1.05-1.10 at the ends,
1.30 for m2_1). Run lengths: ga, m2_a, m4_a, m2_s, m4_s 1M; g1, m2_1, m4_1 5M. MPSRF at 200k: ga 1.34, g1 5.69;
m2_a 1.27, m2_s 1.37, m2_1 5.24; m4_a 1.20, m4_s 1.33, m4_1 2.72. Figure: `compare/mpsrf_all.png`.

- Same update, different parameterization: MSM all-at-once needs 1.3× (2×2) and 1.6× (4×4) fewer solves than ga;
  MSM 4×4 one-at-a-time needs 1.8× fewer than g1; **MSM 2×2 one-at-a-time is slower than g1** (MPSRF 1.30 against
  1.16 at 5M). Part of every MSM gain comes from its smaller, narrower target (pilot and the a-arms show it with the
  update held fixed).
- One-at-a-time arms: their MPSRF rises between about 3k and 20k iterations before it falls (chains drift apart
  first). With one shared β the per-coordinate acceptance spreads 6-93% (g1), 8-87% (m2_1), 11-81% (m4_1) while the
  pooled rate is on target, which is a large part of their slowness.

### Acceptance and step sizes

| arm | ga | g1 | m2_a | m4_a | m2_1 | m4_1 | m2_s | m4_s |
|---|---|---|---|---|---|---|---|---|
| frozen β | 0.0172 | 0.248 | 0.0177 | 0.0201 | 0.251 | 0.247 | 0.0213 | 0.0608 |
| mean AR | 25.5% | 52.4% | 25.5% | 25.6% | 51.1% | 51.2% | 50.4% | 50.5% |
| AR range over scan groups | — | 6-93% | — | — | 8-87% | 11-81% | 46-55% | 34-61% |

### Posterior (`compare/fields_all.png`, `compare/relerr_all.png`)

| target | arms | relative error to the data, median [5%, 95%] | mean pointwise sd of log κ | RMSE of the posterior-mean log κ vs truth | RMSE of the posterior-mean pressure vs truth |
|---|---|---|---|---|---|
| global | ga / g1 | 0.00666 [0.00564, 0.00777] / 0.00667 | 0.608 / 0.624 | 0.622 / 0.619 | 1.7e-3 |
| MSM 2×2 | m2_a, m2_s, m2_1 | 0.0071 [0.0061, 0.0082] | 0.538-0.549 | 0.647-0.652 | 2.4e-3 |
| MSM 4×4 | m4_a, m4_s, m4_1 | 0.0072 [0.0063, 0.0082] | 0.466-0.472 | 0.592-0.599 | 2.7e-3 |

- **The global reference is confirmed:** ga and the converged g1 (very different samplers) agree on the misfit
  distribution, the field sd (0.61 vs 0.62) and the posterior mean. Within each MSM partition the three arms agree too.
- **MSM posteriors are narrower and fit the data slightly worse:** log-κ sd 11% (2×2) and 23% (4×4) below the global
  reference; relative error 0.0071-0.0072 against 0.0067; pressure-mean error 1.4-1.6× the global one.
- **Interface artefact:** the 4×4 sd maps have low-variance horizontal bands at y = 0.25, 0.5, 0.75, the 2×2 maps a
  weaker band at y = 0.5: where the projected prior variance falls to about 35% of the global one (pre-run checks).
- No arm recovers the low-permeability feature near (0.9, 0.8) of the truth; the data do not constrain it.
- The relative error of about 0.007 (7 ε) is what the repo's relative-error likelihood implies: it uses ε²‖d‖² as the
  variance of the whole residual, about √512 times wider per datum than the added noise, so a posterior with about 64
  active directions sits near ε√64. It is not a failure to fit.

### Against the paper's Example 2

| | paper (4 chains × 170k, two-stage, interface averaging, β = 0.75) | ours at 170k (64 chains, one coefficient at a time) |
|---|---|---|
| global | MPSRF ≈ 10, max PSRF ≈ 7.5, no sign of convergence | g1: 5.9 / 5.5 |
| MSM 2×2 | slightly above 4×4 (≈ 1.5) | m2_1: 5.6 / 2.0 |
| MSM 4×4 | 1.4 / 1.2 | m4_1: 3.0 / 1.9 |
| acceptance | 50% / 54% / 55% (fine stage) | 51% (tuned) |

- The paper's ordering for one-at-a-time updates (global worst, 4×4 best) is reproduced; our 2×2 is much closer to
  global than theirs, and run to convergence 2×2 is the slowest of the three.
- Not directly comparable: with 4 chains the between-chain matrix has rank ≤ 3, so their 64-parameter MPSRF tests at
  most 3 directions; their likelihood is wider (σ_F² = 10⁻³ on absolute pressures, written exp(−‖r‖²/(2σ²)) in
  eq. (6) with Σ = I/(2σ²); our whole-residual variance ε²‖d‖² = 2.0e-4 is 5× smaller, or 2.5× if their code omits the
  2); two-stage filter; interface averaging instead of projection.
- The paper only tested one coefficient at a time. All-at-once or subdomain updates converge 8-20× faster here in
  every parameterization, which shrinks the MSM advantage from "global does not converge" to 1.3-1.6×, at the price
  of the narrower posterior above.

### Open

- m2_1: extend to about 10M (`bash cluster/submit_ex2_extend.sh 10000000 m2_1`) if its converged value is wanted.
- IACT / ESS per forward solve after burn-in (`experiments/iact_ess.py`) would measure mixing after the transient,
  which the MPSRF crossing does not.

## Pilot (here, 4 chains, 20k warm-up + 40k production; not a result; superseded by the results above)

The warm-up reached its target in every arm (last 30%: 26% for ga, 50–51% otherwise); β: ga 0.017, g1 0.22,
m2_1 0.24, m4_1 0.25, m2_s 0.022, m4_s 0.060. One iteration costs about 0.36 ms (≈ 75 s per 200k-iteration chain).
No arm is near MPSRF 1.2 at 40k with 4 chains. The pipeline (extension from 20k to 40k, post, compare) ran end to end.

## Running (cluster login node, from the repo root; the runs above were made on Ganymede2, cpu-preempt and g1mig)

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

## Follow-up (2026-12-07): wider likelihoods, and global block arms

**Question.** When does MSM help most: when the data are more or less informative? The study is repeated with the
likelihood made 2 and 4 times wider on the same data (truth seed 2029, noise ε = 0.001, unchanged). The likelihood is
Φ(θ) = K‖d − Op(θ)‖²/(2ε²‖d‖²) = K e(θ)²/(2ε²), with e the relative error; a width of σ_R = 2ε (4ε) is K = 1/4 (1/16),
set with `--lik-scale`. Every other setting is unchanged: KLE, partitions, local dimensions, 64 chains, warm-up of
20,000 iterations with a new β per arm (the posterior widens, so the step size changes), restart from fresh prior
draws with β frozen, targets 25% (all at once) and 50% (otherwise), burn-in 10,000. First run lengths: 2M for
the one-coefficient arms (g1, m2_1, m4_1), 500k for all others (a wider likelihood brings the posterior closer to
the prior, which pCN samples easily). Arms that have not stayed below MPSRF 1.2 are extended from their checkpoints,
which gives the same result as a longer first run: `STUDY=p0_25 bash cluster/submit_ex2_extend.sh 1000000 <arm ...>`.

**Precision.** The likelihood is Gaussian in the residual r = d − Op(θ) with covariance Γ = (ε²‖d‖²/K) I_M; its
precision is w = K/(ε²‖d‖²) per datum (4,879 at K = 1). The noise precision is 1/σ_p² ≈ 2.5e6 = M w at K = 1: the
likelihood is M = 512 times wider than the noise, and Φ(θ*) = K/2 (a likelihood matched to the noise is K = M).

**The paper's likelihood on this scale.** σ_F² = 10⁻³ on absolute pressures, Φ = ‖r‖²/(2σ_F²): precision 1,000 per
datum, K = 0.205 (0.41 if the code omits the 2). The K = 1/4 study is therefore close to the paper's setting.

**New arms (all widths).** Global pCN in blocks of consecutive θ (eigenvalue order), cycled, with the block equal to
the MSM local dimension: `gb16` (16 at a time, 4 blocks, the global counterpart of m2_s) and `gb4` (4 at a time,
16 blocks, the counterpart of m4_s); target 50%, 1M iterations. Prior test (likelihood off): sample covariance of θ
within 0.07 of I (Frobenius / 8), as for the other arms.

**Convergence measure.** MPSRF on the full 64-dimensional state each arm moves: θ for the global arms, all 64 local
coefficients c for MSM (the native entry of `post_summary.json`); the range coordinates stay as a second entry.

**New output.** `run_ex2_post.py` saves the median over chains of the relative error at 800 log-spaced iterations
(`curves.npz`: `relerr_median_its`, `relerr_median`); `run_ex2_compare.py` overlays them for all arms in
`compare/relerr_median_all.png`. Arms post-processed before this change have no median trace; rerun their post step
to add it (`python experiments/run_ex2_post.py --dir runs/ex2_msm_2026-12/<arm> --tail-start 10000 --field-stride 500
--trace-chains 8 --seed 11`, with `--field-stride 2500` for g1, m2_1, m4_1).

**Running.**

    bash cluster/submit_ex2_p0_25.sh                 # sigma_R = 2 eps (K = 1/4): 10 arms -> runs/ex2_msm_2026-12_p0_25/, then the comparison
    bash cluster/submit_ex2_p0_0625.sh               # sigma_R = 4 eps (K = 1/16): 10 arms -> runs/ex2_msm_2026-12_p0_0625/
    bash cluster/submit_ex2_extra_gb16_gb4.sh        # original width: gb16, gb4 -> runs/ex2_msm_2026-12/, then the comparison

Generated by `python cluster/gen_ex2_sbatch.py --lik-scale 0.25 --n-iter 500000 --n-iter-coord 2000000` (and the same
with `0.0625`), and `--lik-scale 1 --arms gb16 gb4` (1M, as the original arms); time limits 60 min + 20 min per million. Return the results with `bash cluster/return_ex2.sh runs/ex2_msm_2026-12_p0_25`
(and `_p0_0625`) and `bash cluster/return_ex2.sh` (the latter now also stages gb16 and gb4).
