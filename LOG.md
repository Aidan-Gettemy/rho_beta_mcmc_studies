# Run log

One entry per real run: date, command, settings, headline numbers, what changed.
Quick (`--quick`) smoke runs are not logged; they go to `runs/quick/`, which git ignores.

## 2026-09-26 - E2 grid study on the July data (`runs/july_raw/`)

- Command: `make e2 ROOT=runs/july_raw ARGS="--truth-mode raw --seed-scheme legacy --n-workers 2"` (legacy seeds were the only scheme at the time), plus the setup and combined reports
- Settings: 5×5 grid, β ∈ {0.5, 1, 2.3, 5, 10} × ρ ∈ {0.5, 1, 1.5, 2.25, 3}; 4000 iterations, 2000 burn-in per chain; r = 56
- Data check: σp = 3.61e-3, K*_obs = 3.19, Ḡ = 0.286, which matches the July reports exactly
- Result: every pair fits at RMS/σp 1.31–2.77 (July report: 1.4–2.5); best Φ 100–421 (July: 110–268) against the floor of 64; acceptance 0.08–0.21. The top row (ρ = 3) is warmest, as in the July report.
- Open: the upper ends of RMS/σp and best Φ are wider than in the July report (not yet investigated). Runtime 0.6 min on 2 cores.

## 2026-09-27 - Faster solver, cluster workflow, frozen KLE basis (PR #2)

- Solver: `brho/fv.py`, one 2D/3D permeameter. The numba CSR fill follows the slab solver (NumPy fallback, identical values). The solver is `splu` + MMD_AT_PLUS_A in 2D and Jacobi-scaled CG in 3D. It matches the July solver to 1e-14 (`tests/test_fv.py`).
- Timings here, without numba: 100×100 went from 32 ms to 22–27 ms per solve and 30³ from 5.5 s to 0.14 s. The numba speed-up still needs measuring on the cluster (`make bench`).
- KLE: separable (Kronecker) build above 4,096 cells. It is exact (same spectrum and truncated covariance to 1e-12) and builds 100×100 in 0.01 s.
- Finding: the covariance has repeated eigenvalues, so `eigh`'s basis rotates with the BLAS thread count. On this machine 20 of 56 modes rotated, and the same θ gave log K differing by up to 1.1. Fix: setup saves `kle.npz`, and every chain and report loads it.
- Check: rerunning July E2 with pinned threads and a recomputed basis gives different chains (per-pair RMS/σp moves by up to about 0.5; range 1.28–2.26 against the committed 1.31–2.77) but the same conclusion. With the July basis frozen (`runs/july_raw/results/e2_grid/kle.npz`, added), the rerun reproduces the committed chains to 1e-15.
- Implication: one 4,000-iteration chain per grid pair gives noisy per-pair numbers. Read the pattern, not individual disks, or run several chains per pair on the cluster.
- Seeds: `SeedSequence([seed0, k])` is now the default, and `--seed-scheme legacy` gives the July seeds.

## 2026-09-27 - Gauss-Legendre Nyström KLE (port of KLE_matlab) and build-once store

- `brho/kle.py` now has four builders: the discrete `dense` and `kron`, and the new
  Nyström `nystrom` (full, any kernel) and `nystrom_sep` (tensor of 1D weighted
  problems, for separable kernels). `auto` keeps the dense discrete KLE up to 4,096
  cells and uses `nystrom_sep` above.
- Checks: the midpoint-rule Nyström at the cell centers equals the discrete KLE
  (1e-12); the separable and full Nyström solvers agree (spectra 1e-13, covariance
  1e-11, 2D and 3D); the July path is bitwise unchanged; the legacy frozen basis
  still loads.
- Convergence (sq-exp, 16×16 output): at ℓ = 0.1, nq = 20 gives 5e-7 and nq = 30
  machine precision; your ℓ = 0.022 example needs nq = 80 (7e-5; nq = 60 is 6% off).
  Rule: nq ≈ 3/ℓ. Each build records `nq_check`.
- Your MATLAB example (ℓ = 0.022, nq = 80, 95%) gives r = 1,025 modes in 0.24 s on the
  separable path and 93 s on the full one. That means a sampler dimension of about
  1,000 at that ℓ.
- A Nyström study at 16×16 (ℓ = 0.1, nq = 30) keeps r = 58 modes against 56 for the
  discrete KLE (95% of the continuous trace, plus tied modes). The field variance is
  lower in the corners (about 0.89), the usual effect of truncating near a boundary.
- Workflow: setup steps load the basis and truth from `$BRHO_ROOT/store/`, or build
  them once under a lock. E4 checks that the curve's basis is the sampler's basis.
- Bug fixed: a refused E4 setup used to delete the existing chains before refusing.
  Validation now happens first.
- Not verified here: a direct comparison with the MATLAB output. Octave is not
  available in this workspace; `benchmarks/kle_compare_matlab.py` prints and saves
  the eigenvalues to compare.

## 2026-09-27 - E1 driver: naive global pCN on (θ, β, ρ), mpi4py

- New: `brho/naive.py` (kernel, resumable chain, field reconstruction),
  `experiments/run_e1_naive.py` (mpi4py driver, one chain per rank; process-pool
  fallback without MPI), `reports/report_e1.py`, `cluster/slurm/mpi_e1_naive.sbatch`.
- Saved per chain: per-iteration acceptance, Φ, relative error, log β, ρ, level
  and amplitude (float32); every `thin` iterations θ, β, ρ, Φ and p_obs (float64),
  from which the report rebuilds log K and full pressure fields exactly (tested).
  Resuming from a checkpoint is bit-identical to an uninterrupted chain (tested).
- Local demo (4 chains × 30k iterations, standardized truth, prior
  β ~ logN(0, 1), ρ ~ logN(0, 0.75²); not a production run): acceptance 26.7%
  after adaptation (step 0.0066); relative error 0.026–0.030 against noise 0.021,
  still decreasing. The chains end at different pairs, (β, ρ) = (2.57, 1.10),
  (1.29, 1.44), (2.15, 1.22) and (1.86, 0.98), against the truth (2.3, 1.5).
  Spread of chain means over the prior sd: log β 0.26 and ρ 0.14, against level 0.04
  and amplitude 0.08. PSRF is > 2 for all four: global pCN mixes slowly at this length.
- For the cluster: 64 chains × 200k iterations (the sbatch default). Expect the level
  to settle while β and ρ stay spread.
- Not verified here: a real mpi4py run (not installable in this workspace). The MPI
  code path ran against a one-rank stand-in for COMM_WORLD.

## 2026-09-27 - E1 blocked pCN (the standard) vs global pCN

- Why: the global move adapted to a step of about 0.005. The curvature of Φ in the
  whitened coordinates is dominated by ξ_β: β scales the whole field, and the inflow
  data measure the field level very precisely. The top eigenvalue is 3.1e5, against
  1.4e4 next; the typical θ direction has about 80. A single step must respect the
  stiffest direction (σp = 5.4e-3, 1% of the pressure range; precision 3.4e4).
- New default `--move blocked`: A) pCN on θ, B) pCN on (ξ_β, ξ_ρ), with separate
  adapted steps and 2 solves per iteration. `--move global` is kept. Each move writes
  its own folder (`e1_blocked`, `e1_global`), and the report compares them at equal
  PDE solves.
- Local comparison (4 chains, 60k solves each, not a production run):

  | | blocked | global |
  |---|---|---|
  | steps | θ 0.016, hyper 0.0066 | 0.0066 |
  | median relative error (noise 0.0214) | 0.0248 | 0.0270 |
  | log β: spread / prior sd (PSRF) | 0.26 (5.8) | 0.32 (5.3) |
  | ρ | 0.04 (1.18) | 0.16 (5.3) |
  | level | 0.03 (1.49) | 0.03 (1.90) |
  | amplitude ρ·std(G) | 0.00 (1.00) | 0.10 (2.2) |

- Finding: with the blocked sampler, β (the split between log β and the mean of the
  Gaussian field) is the non-identified direction: β ranges from 1.4 to 2.9 across
  chains. ρ and the amplitude are identified, weakly, through the prior
  normalization of θ (non-uniqueness report, Remark 2). ρ was still rising toward
  the truth of 1.5 at this length (about 1.3). The apparent ρ drift under the global
  move was mostly slow mixing.
- Cluster: `MOVE=both sbatch cluster/slurm/mpi_e1_naive.sbatch` runs both at 400k
  solves per chain, followed by the comparison.

## 2026-09-27 - 32×32 default grid, 512 chessboard observations

- Default `n = 32` (h = 1/32): ℓ = 0.1 is resolved by 3.2 cells, against 1.6 on
  16×16. Observations are the fine chessboard: 512 cells. `Problem` warns when
  n·ℓ < 3. The July runs and tests use `--n 16` explicitly and stay exact.
- Cost: 1.45 ms per solve (0.46 ms at 16×16). The KLE is still dense and r = 57
  at 95%; σp = 5.8e-3 (1% of the pressure range).
- Four times the data tightens the posterior. Local blocked E1 (4 chains × 20k
  iterations) adapted to steps θ 0.0059 and hyper 0.0033 (at 16×16: 0.016 and
  0.0066). It is not converged at this length (PSRF 3–17), with relative error
  0.025 against noise 0.020. The E2 grid at 4,000 iterations reaches RMS/σp
  1.4–3.2 and best Φ 477–2,115 against a floor of 256: longer chains are needed
  at 32×32.
- Finding, truncation floor: the best Φ reachable in the truncated KLE span (true
  β and ρ, log K projected onto the basis):

  | grid, obs | 95% (r) | 99% (r) | 99.9% (r) | floor |
  |---|---|---|---|---|
  | 16×16, 128 | 203 (56) | 78 (86) | 67 (129) | 64 |
  | 32×32, 512 | 682 (57) | 310 (89) | 240 (136) | 256 |

  At 95% energy the model cannot fit the data to the noise level (2.7–3.2× the
  floor). This is the offset the July report attributed to truncation, and the
  likely cause of its 65% band coverage. 99% brings it to 1.2×.

## 2026-09-27 - Relative-error likelihood as the default (advisor's convention)

- Φ = ‖d − G‖²/(2σ_rel²‖d‖²) = relerr²/(2σ_rel²), using the global normalized L2
  norm, as in `normaL2squared` in `MCMCpar.py`. σ_rel = ε/√n_eff; only the ratio
  matters: (0.02, 128) ≡ (0.04, 512). The default is σ_rel = 1.77e-3. Set σ_rel
  directly with `--sigma-rel`, or through the pair.
- It equals the absolute form with a per-sensor sd of σ_rel‖d‖, which grows like
  √n_obs, so the information does not rescale with grid or sensor count. That is
  appropriate here because the misfit is dominated by model error (the 95% KLE
  floor is 2.7–3.2× the noise), which is correlated between sensors.
- Floor at the truth: 16×16: 73 (absolute 64); 32×32: 61 (absolute 256). The
  32×32 likelihood carries 0.24 of the absolute weight.
- 32×32 blocked E1 (4 chains × 20k, local): steps θ 0.0117 and hyper 0.0066,
  against 0.0059 and 0.0033 with the absolute likelihood (16×16 absolute: 0.016
  and 0.0066).
- Old manifests without the key load as `absolute` (config.LEGACY_DEFAULTS), so
  the committed July run is unchanged.
- Confirmed: `MCMCpar.py` / `mcmctools` take a σ = s and use relerr²/(2s²), the
  same form. So `--sigma-rel s` reproduces their likelihood exactly, and our
  default equals s = 1.77e-3.

## Pending decisions before E3 and E4 at full budget

1. Truth: `standardized` (default) or `raw`
2. Curve statistic: `ratio_of_mean` (default) or `mean_of_ratio`
3. Accepted: the ridge move costs one solve with the curve (3 solves per iteration)
4. Accepted: the ρ prior is truncated at the curve range, ρ ≤ 5 (1.6% of prior mass)

## 2026-09-27: MPSRF / PSRF of all theta (MATLAB convention)
- `brho/mpsrf.py` ports getMSPRF (MPSRF; PSRF = worst component) and the
  crossing read-out (first point after the first 10 with MPSRF < 1.2,
  linearly interpolated).  `reports/report_mpsrf.py` draws the curves for
  theta (r dims) and (theta, log beta, log rho), and runs at the end of the
  E1 job and in report_all.
- Curve exactly as computeMPSRFcurve: points at thinned counts
  k = step + iter_burn : step : n, window iter_burn : skip : k (growing,
  starts at sample iter_burn, every skip-th sample); x = k * thinning.
  With thin = 200, the default iter_burn = 10 drops only the first 2000
  iterations; the E1 adaptation runs to 20000 (use --iter-burn 100 to drop it).
- E1 blocked run 2026-09 (64 chains, 200k it., r = 57): log beta PSRF 2.10,
  rho 1.21, level 1.15, amplitude 1.11; chains settle at relerr 0.0253 vs
  noise 0.0196 (KLE truncation: the full-rank truth has 5.5% of its energy
  outside the 57 modes).  Kept: full-rank truth, 95% energy.

## 2026-09-28: E3 beta_bar(rho), 40 rho x 1024 realizations (runs/e3_curve_2026-09)
- Decisions: rho_max stays 5; statistic ratio_of_mean.
- rho = 1.5: beta_bar 2.18 vs beta_true 2.3 (-5%); 5-95% of beta_i 1.27-4.14;
  KLE vs full-rank Cholesky: 1% at the truth.
- The std of beta_i explodes (0.95 at rho 1.5, 80 at 3, 2.7e5 at 5).  Cause:
  sd(log beta_i) = sd(log Keff_i) grows with rho -- the realization's own
  level (sd Gbar = 0.231 exactly for sq-exp, l = 0.1; R^2 0.96 at rho 0.56)
  plus flow structure (series low-K bands; skew of log Keff -0.8 at rho 5,
  level R^2 0.15).  Near-lognormal: std/median ~ exp(s^2).  ratio_of_mean
  averages Keff (s.e. 1-11% of mean) so the curve is stable; mean_of_ratio
  inherits the tail (9.5e3 at rho 5).  Full note for the paper:
  project doc claude/e3_beta_curve_spread_note.md.
## 2026-09-27: E2 grid, 32x32, relative likelihood (sigma_rel 2e-3)
- 25 fixed-(beta, rho) pCN chains, 50000 it. (10000 burn), same KLE basis and
  full-rank truth as E1 (runs/e2_grid_2026-09).  Acceptance 0.20-0.30.
- Posterior-mean RMS/sigma_p 1.14-1.24 for every pair with rho >= 1 (beta from
  0.5 to 10, a factor 20); 1.36-1.41 for rho = 0.5.  beta is not identified;
  rho is bounded below by the data only (too little variability to fit).
- ||theta||^2 / r (prior value 1) goes 4-7.5 at rho = 0.5, ~1.0 at rho = 1.5
  (the truth), 0.3-0.6 at rho = 3: the prior penalty on theta is what points
  at rho; posterior-mean log K maps agree across beta at fixed rho.
- Link to E1: MPSRF(theta) final 2.17 (never below 1.2); worst PSRFs are
  theta1 (1.87) and theta5 (1.63), the modes that carry the spatial mean,
  i.e. the ones that absorb a change of log beta.

## 2026-09-28: DECISIONS after E4, and E5 (beta free, soft curve prior)
Why: E4's hard constraint beta = beta_bar(rho) gives beta an interval of sd
0.05 around a curve value 5% below the truth.  The pressures fix the level
log beta + rho * Gbar, and only the theta prior separates beta from Gbar, so
the honest posterior sd of log beta is ~ rho / |c| = 0.32 at rho = 1.5
(|c| = 4.65, c = KLE coordinates of the constant field; also rho * sd(Gbar)
= 0.35).  E1's pooled chains already spread over 0.37.

Decided (Aidan, 2026-09-28):
1. Main demonstration uses a truth in the samplers' own 57-mode KLE:
   truth_mode "kle" = the E1-E4 (standardized, seed 2026) field projected onto
   the KLE span (theta_true = T^+ G; spatial mean 0.001, sd 0.97,
   |theta|^2/r = 1.27), i.e. the same field minus its small scales.
   Alternative "kle_raw" = the raw draw projected (exactly N(0, I) in theta,
   but its spatial mean is 0.35 = 1.5 prior sd, which offsets beta by design).
   Projection keeps the truth machine-independent (eigh may rotate tied modes); noise added to the pressures (1% of range) and to Keff
   (sigma_e = 0.05) exactly as before.  This removes the truncation floor;
   the inverse crime is deliberate and must be stated in the paper.  The
   full-rank "standardized" runs (E1-E4 above) stay as the robustness check.
   Run it in its own study folder (runs/cluster_kle), E3 first (K* changes).
2. beta is FREE with the soft curve prior of report.pdf, Remark 3:
   log beta | rho ~ N(log beta_bar(rho), s(rho)^2), s^2 = (E3 scatter of
   log Keff_i)^2 + sigma_e^2.  Likelihood = pressures only, so K* is used
   once (through the prior).  New move D (beta-theta swap): log beta += delta,
   theta -= (delta/rho) c; log K changes only by the 3.4% (rms) of the
   constant field outside the 57-mode span.  The ridge move C is now free
   (beta fixed, log K exactly unchanged), as in the hierarchical report.
3. sigma_rel stays 2e-3.
4. NO posterior-informed / preconditioned proposal: it would have to be given
   to the naive sampler (E1) too; we keep the group's pCN standard.
Code: brho/samplers.py SoftCurveSampler, config.SoftSamplerConfig,
experiments/run_soft_sampler.py, reports/report_soft*.py,
cluster/slurm/node_e5_soft.sbatch; truth_mode "kle" in brho/truth.py.
Tests: prior invariance of the 4 moves (mutation-checked: dropping the curve
prior ratio from C or D, or the Jacobian, fails the test), C/D preserve log K,
the kle truth lies in the basis.
Values for this truth are in the E5 setup log and manifest (Gbar, G_std,
theta_norm2_over_r, noise_rel, noise floor at sigma_rel = 2e-3).

Local check before the cluster (8 chains x 24k it., 6k burn, truth "kle",
sigma_rel 2e-3, 2 cores): beta 2.23 [1.52, 3.32] (truth 2.3), PSRF 1.015,
ESS 9900; rho 1.39 [1.17, 1.67] (truth 1.5), PSRF 1.04; acceptance A/B/C/D
0.22/0.26/0.46/0.47, steps 0.016/0.041/0.20/0.50; mean Phi 80 (floor 52 +
r/2).  Still slow: level (PSRF 1.36, ESS 50) and theta, which move only
through A's small pCN steps -- the same pace as E4.  A pure level move
(random walk on log beta alone) was tried and dropped: given theta the data
pin the level to ~0.006, so its step adapted to 0.0065 and it did not help.
Move B was changed from pCN on (w, xi_b) to pCN on w with beta fixed: the
joint version dragged the level along with beta_bar(rho) and adapted to a
step of 0.010 (now 0.041).
## 2026-09-28: E4 three-step sampler, 64 chains x 150k it. (runs/e4_sampler_2026-09)
- Prior test (16 chains, Phi = 0) passed: w mean/sd -0.042/0.953 vs truncated
  N(0,1) -0.041/0.955; sd(Gbar) 0.231 vs 0.227; ridge acceptance 45%.
- rho 1.509 [1.26, 1.83] (truth 1.5), PSRF 1.035, ESS ~2500.  E1: log beta
  PSRF 2.10.  theta_norm2/r = 1.00; mean Phi 80 (same fit as E1).
- beta = beta_bar(rho) 2.18 [2.12, 2.29] misses 2.3: the curve's own 5%
  offset at rho 1.5 (E3); the interval carries only rho's uncertainty, not
  the realization spread of E3 (1.27-4.14).  To discuss for the paper.
- level 0.867 [0.74, 0.95] covers 0.833 but PSRF 1.20: a few chains dip to
  0.5-0.6 for tens of thousands of iterations (mean-carrying theta modes).
- MPSRF of all theta at equal work: E4 1.66 vs E1 2.17 (448k vs 400k solves);
  neither crosses 1.2.  E4: worst single PSRF 1.33 (21/57 above 1.2, spread
  over modes); E1: worst 1.87 (theta1), 5/57 above 1.2.

## 2026-09-28: E6 planned (adaptive theta proposal for BOTH samplers); spectrum check first
Revises decision 4 above (no posterior-informed proposal).  Reason: E5 fixed
beta and rho (PSRF 1.007 / 1.024, honest beta width); what is left is theta
only (pCN step 0.012 in E1, E4 and E5 alike; 22/57 modes at PSRF 1.2-1.28;
level moves only through the theta move).  Plan (report "E5: the
hyperparameters converge, theta does not", 28 Sep): generalized pCN for the
theta move, reference N(m, Gamma) estimated from pooled burn-in and frozen,
given identically to E1 (E6a) and E5 (E6b), same truth, sigma_rel, budget.
Expected: E6b converges, E6a still fails on log beta (a theta-only proposal
cannot move along E1's theta-beta ridge); reported either way.
Step 0, before any sampler code: reports/report_spectrum.py on the existing
E1 (kle truth) and E5 chains.  The argument needs (1) posterior sds of theta
spread over orders of magnitude, (2) pCN step ~ smallest sd, (3) in E5, PSRF
per principal direction growing with its sd; in E1, the worst direction
aligned with c.  If the spectrum is flat, stop and rethink.
## 2026-09-28: E5 on the cluster (runs/e5_kle_2026-09), truth_mode kle
64 chains x 150k it. (30k burn), sigma_rel 2e-3, same budget as E4.
- Prior test (likelihood off): w -0.041/0.954 (target -0.041/0.955), xi_b
  -0.001/1.000, corr 0.002, |theta|^2/r 1.000, cov error 0.027 (direct 0.028).
- rho 1.472 [1.23, 1.78] (truth 1.5), PSRF 1.024, ESS 3840.
- beta 2.15 [1.43, 3.23] (truth 2.3), PSRF 1.007, ESS 38800; sd(log beta)
  0.247 = the prediction from theta prior (0.32) + soft prior (0.377)
  combined: 1/sqrt(1/0.32^2 + 1/0.377^2) = 0.244.
- level 0.864 [0.74, 0.94] (truth 0.835), PSRF 1.16, ESS 660: a few chains
  make slow excursions to 0.55-0.6 (the theta-limited direction).
- mean Phi 70 vs floor 52 (+ r/2 at most); log K pointwise 90% coverage 94.6%
  (82% with the full-rank truth): no truncation floor any more.
- Acceptance A/B/C/D 0.25/0.26/0.46/0.46; steps 0.012/0.041/0.20/0.50.
- MPSRF of all theta at equal work (MATLAB convention): E5 1.56 at 448k
  solves vs E1 (same truth) 2.05 at 400k; neither crosses 1.2.  E1 worst
  components log beta 1.96, theta1 1.85, theta5 1.56 (the beta ridge); E5
  worst 1.28, 22/57 above 1.2, spread over modes (theta-pCN pace).
- E1 on the same truth: log beta PSRF 2.03, chain-mean spread 0.29 prior sd;
  relerr 0.0236 vs noise 0.0203.

## 2026-09-28: spectrum check results (runs/e5_kle_2026-09, PR #30)
- theta posterior widths (sqrt eig of pooled cov): 0.05 to 0.97 (E5), 0.05 to
  1.08 (E1); smooth decay, no gap.  E1 and E5 spectra coincide (same theta
  posterior) except E1's broadest direction.
- Mixing: PSRF along each principal direction rises with its width (rank
  corr. +0.89 E5, +0.85 E1); all directions above 1.2 have width > 0.7;
  within-chain variance is ~0.65 of pooled in the 5 broadest, ~0.95 in the
  20 tightest.  E1's worst direction (PSRF 1.74) is aligned with c (cos
  0.88): the beta ridge.  In E5 the c-aligned direction has PSRF 1.13.
- NOT as predicted: pCN step 0.012 is 1/4 of the narrowest marginal width,
  and sum_k (s/sd_k)^2 = 0.44, far below ~5.7 for a Gaussian random walk at
  25%.  The marginal covariance does not explain the step size.  Likely
  reason: move A holds (beta, rho) fixed, and given them the data pin the
  level direction (Gbar); marginally that direction is wide (0.72 = sd(log
  beta) / (rho * 0.231)) because beta moves.  Consequence for E6: Gamma must
  be the covariance of theta GIVEN (beta, rho), not the pooled covariance.
  report_spectrum.py now estimates it (Schur complement); rerun to confirm.

## 2026-09-28: E6 detour closed (considered, not pursued); plan = extend E1 and E5
Conditional spectrum (PR #32, Cov(theta | log beta, log rho), Schur estimate):
width along the level direction 0.72 -> 0.19 given (beta, rho) (E5; E1 0.98
-> 0.21) = the level's own posterior sd (0.062 / (1.47 * 0.231)); narrowest
width 0.051 -> 0.037; sum (s/sd_k)^2 only 0.44 -> 0.54 (a Gaussian random
walk at 25% would need ~5.7).  So neither the marginal nor the conditional
covariance explains the pCN step 0.012: the theta posterior is locally much
stiffer than its global spread (non-Gaussian).  A covariance-preconditioned
theta proposal is therefore not supported by the data; a Hessian-informed
one might be, but was NOT pursued:
Decided (Aidan, 2026-09-28): the paper's story is (1) beta-rho-theta
non-identifiability (E1, E2) and (2) a corrected sampler that is not much
more expensive and needs one extra datum (K_eff -> soft curve prior, moves
C and D).  A new theta proposal (covariance or Hessian) would blur that
story and is not what the advisor's industrial codes use.  Decision 4 of
2026-09-28 (plain pCN for theta, same in E1 and E5) STANDS.  The E6 section
of the E5 report and its step-size argument (Sec. 5, point 3) are
withdrawn.  report_spectrum.py stays as a diagnostic.
Requirement (advisor): theta itself must reach MPSRF < 1.2 in one method
and not in the other.  Extrapolation of the existing curves (power law on
the last half): E5 crosses at ~290k it. (~870k solves), E1 at ~1.1M it.
(~2.2M solves).  Plan: extend both runs from their checkpoints to equal
work, 1.2M PDE solves per chain: E5 150k -> 400k it. (3 solves/it), E1
200k -> 600k it. (2 solves/it).  experiments/extend_run.py raises the
length in the manifest (recorded under "extensions"); RESUME=1 continues
each chain exactly (tested).  Nothing else changes (burn-in, thinning,
frozen steps, truth, sigma_rel).  Expected E1 theta MPSRF at 1.2M solves
~1.4 (extrapolated), i.e. no crossing.

## 2026-09-28: setup stays as laid out (sigma, prior, boundary conditions)
Considered and NOT adopted (Aidan): (a) loosening sigma_rel to 5e-3 or 1e-2
(faster theta mixing, but the beta ridge fattens and E1 may converge too;
possible later sweep: E1 log-beta PSRF vs sigma_rel, E5 alongside);
(b) a flat prior on log beta; (c) the Dirichlet slab.
Notes for the paper: with proper priors E1's posterior is proper and pCN is
ergodic, so E1 converges in principle; its cost grows like (ridge length /
width)^2, the width set by how tightly the pressures pin the level (~sigma).
Claim "impractically slow, and slower as the data sharpen", not "never".
In this flux-driven problem (q = 1 prescribed, pressures measured) the data
see the level, so a flat log-beta prior still gives a proper posterior
(log beta ~ level - rho Gbar, width ~0.32-0.35) and changes E1 little; the
pressures already carry K_eff, so the extra K_eff datum informs beta through
the E3 curve (log beta sd 0.32 -> 0.25) and moves C/D make E5 mix.  Only a
Dirichlet-Dirichlet slab with a flat prior would make E1's posterior
improper (never converges).
Next: extend E5 to 400k and E1 to 600k iterations (1.2M solves each) at
sigma_rel 2e-3; goal theta MPSRF < 1.2 in E5, not in E1.

## 2026-09-29: E5 results at 1.2M solves; plan to convergence; E7 (multiscale) code
Extension to 1.2M PDE solves per chain (runs/e5_kle_2026-09, PR #36):
- E5: theta MPSRF 1.207 (not yet < 1.2); worst single-theta PSRF 1.104, every
  theta below 1.2 from 603k solves; log beta 1.003, rho 1.014, level 1.088
  (ESS 1293); posterior unchanged (beta 2.15 [1.42, 3.21], rho 1.47 [1.23,
  1.79], sd log beta 0.248).
- E1: theta MPSRF 1.339, worst PSRF 1.289 (theta1), theta5 1.238, log beta
  1.318: still the beta ridge.  Trend fits: E5 MPSRF 1.2 at ~1.23M solves,
  E1 at ~1.8M.  Both converge in principle; report the crossing cost of
  each rather than one cut-off.
Decided (Aidan): run BOTH to convergence (E5 -> 667k it., E1 -> 1M it.,
2.0M solves each), then the report.
Next (Aidan): the multiscale (local-KLE) theta innovation of Pereira,
"Variance control in distribution" (July 2026), and Sec. 6 of "Two
parametrization degeneracies" (Sept. 2026), on the 2D problem:
  1. prior test, naive (raw) multiscale innovation -> must fail;
  2. prior test, whitened innovation -> must pass;
  3. E7 = E5 (soft curve prior, moves A-D, same truth and sigma_rel) with
     the whitened multiscale innovation in move A.
  Possibly 3D afterwards (advisor's call).
Code (brho/multiscale.py; SoftSamplerConfig.theta_innovation = global |
ms_raw | ms_white, ms_blocks = 2, ms_local_energy = 0.95; run folders
e5_prior_test_ms_raw / _ms_white, e5_soft_ms_white; INNOV=... in
node_e5_soft.sbatch; experiments/run_ms_prior_test.py = the 2D replica of
Pereira's pure-pCN prior test).  2D operator: 2x2 subdomains, 17 local
modes each (p = 68), Sigma_ms eigenvalues 0.31-1.99, full rank (r_plus =
57), whitening check 2.4e-15.  Local checks (not the study runs):
  pure pCN, 16 x 40k it.: cov error raw 0.338 / whitened 0.026 / direct
  0.019; spatial-mean sd 0.212 / 0.231 / 0.230; per-sample normalized
  collapses both field laws to points.
  full E5 sampler, 4 x 20k it., likelihood off: cov error ms_raw 0.347,
  ms_white 0.089 = direct draws 0.089.
Expectation for step 3 (Sec. 6 of the degeneracies notes): the whitened
innovation is exactly N(0, I_r), so move A has the SAME transition kernel
as global pCN.  E7 must reproduce E5 within Monte Carlo error (posterior,
step size, MPSRF); it demonstrates correctness of the multiscale
machinery, not a speed-up.  The global path is unchanged bit for bit
(tested), so the running E5 extension is unaffected.

## 2026-09-29: E5 and E1 at 2.0M PDE solves per chain (runs/e5_kle_2026-09, PR #38)
- theta MPSRF crosses 1.2: E5 at 1.26M solves (it. 418,847); E1 not by 2.0M
  (final 1.212; trend ~2.03M).  Worst single-theta PSRF crosses: E5 0.60M,
  E1 1.60M.  E5: all 59 components (theta, log beta, log rho) < 1.06 at 2.0M.
- log beta: E5 PSRF 1.002, ESS 36,000; E1 PSRF 1.207, ESS 467 (77x); E1
  chain-mean spread 0.19 vs within-chain sd 0.27; E1 worst components log
  beta, theta1, theta5 (level ridge).  rho ESS 7,095 vs 1,598.  Level ESS
  E5 1,807 vs E1 2,316: the level moves only through the theta move in both;
  per theta move comparable (2.8e-3 vs 2.4e-3), E1 spends 1/2 of its solves
  on theta moves, E5 1/3.
- E5 posterior (stable since 450k solves): rho 1.473 [1.23, 1.79], beta
  2.144 [1.43, 3.21], sd log beta 0.247 (predicted 0.244), level 0.865
  [0.74, 0.94]; log K 90% coverage 95.8%.  One chain's level dips to ~0.2
  near it. 190k and returns.
- Paper claim: E1 converges in principle (proper priors) but its cost is set
  by the level ridge; at this sigma_rel it is 1.6-2.7x costlier in theta and
  77x less efficient in beta than E5, which needs one extra datum (K_eff).
- Progress report (LaTeX, 29 Sept) written from these runs.  Next: E7
  multiscale prior tests (ms_raw, ms_white) and E7 = E5 + whitened
  multiscale theta innovation (PR #37).

## 2026-09-29: multiscale prior tests (study runs) -- raw fails, whitened passes
Standalone pure-pCN test (experiments/run_ms_prior_test.py, 16 x 40k it.,
runs/e5_kle_2026-09/tables/ms_prior_test): cov(theta) error / spatial-mean sd
/ pointwise variance-to-target: direct 0.019 / 0.230 / 0.99-1.01; raw 0.340 /
0.212 / 0.34-1.13 (collapse along the subdomain interfaces, lowest at the
centre cross); whitened 0.026 / 0.231 / 0.99-1.02; per-sample normalized 0.225
/ 0.000 / 1.01-1.18 (spatial mean and field variance forced to points).
Full E5 sampler, likelihood off, 64 x 150k it. (e5_prior_test_ms_raw /
_ms_white): cov error 0.333 / 0.028 (direct 0.028); spatial-mean sd 0.216 /
0.232 (0.231); field variance 0.836 / 0.899 (0.899); pointwise ratio 0.36-1.13
/ 0.99-1.01.  ms_raw also shifts the hyperparameters slightly (w mean -0.061
vs -0.041, xi_b sd 0.979 vs 1; ms_white -0.040 / 1.000): the wrong theta law
leaks into rho and beta, plausibly through the ridge move (theta norm <->
rho).  Next: E7 = E5 with ms_white, 667k it. (2.0M solves).
Housekeeping: these results were first exported to runs/results-ms-prior-full
(PR #46; a full copy of the study); the 16 new files were moved into
runs/e5_kle_2026-09 and the 74 duplicates removed.  export_results.sh now
warns when the name looks like a branch name (results-...).

## 2026-09-29: 3D study -- settings (confirmed by Aidan) and code
Mirror of the 2D main study, only the dimension changes: unit cube 16^3
(4,096 cells), ell = 0.2 (3.2 cells per ell as in 2D), sq-exp, separable
Nystrom KLE nq = 40, 95% energy -> r = 78 (2D: 57); unit influx at x = 0,
p = 0 at x = 1, no flow on the side faces (the data see the level, Lemma 2);
3D chessboard sensors, 2,048 (half the cells); truth kle, beta 2.3, rho 1.5,
noise 1% of the pressure range, sigma_e 0.05, relative likelihood
sigma_rel = 2e-3; priors as in 2D.  Level ridge: |c| = 4.44, honest sd of
log beta rho/|c| = 0.34 (2D 0.32); sd(Gbar) = 0.274 (2D 0.231).  Solve ~10
ms, so 2.0M solves per chain ~5.5 h.  Study folder runs/cluster_3d, export
runs/e5_3d_2026-09.  Expected 3D-specific result: E3's curve bends
differently (Matheron f(rho) = exp(rho^2/6) grows in 3D; damped on a finite
plug).  Local tiny-budget check: K* = 2.846 (2D 2.036); multiscale 2x2x2,
16 local modes each (p = 128), Sigma_ms eigenvalues 0.13-3.44, whitening
3.5e-15; pure-pCN prior test (16 x 4k it.): raw spatial-mean sd 0.202 vs
0.273 (Pereira's 3D plug: 0.204 vs 0.276), pointwise ratio 0.17-1.29;
whitened 0.274, 0.93-1.06; normalized collapses.
Code: ProblemConfig.dim (2 | 3; 2D store keys unchanged, tested);
Problem builds Permeameter((n,)*3) for dim 3; plotting.field / line show the
mid-plane z = 0.53 in 3D; multiscale is dimension-generic (2x2x2 blocks).
Tests: 3D problem (flux scaling p(cK) = p(K)/c, truth in the KLE), E5 steps
with the likelihood on and the ms_white prior test in 3D, 2x2x2 whitening
exact, slice plotting.
## 2026-09-29: E7 (E5 + whitened multiscale theta innovation), 2.0M solves (PR #49)
64 chains x 667k it., same study, seeds and settings as E5; only move A's
innovation differs (ms_white, 2x2 subdomains, p = 68, whitening check 2.6e-15).
                          E5 (global pCN)        E7 (multiscale, whitened)
theta MPSRF crosses 1.2   1.26M solves           1.20M solves
worst theta PSRF < 1.2    0.60M                  0.70M
final MPSRF / PSRF        1.122 / 1.059          1.107 / 1.062
theta step (move A)       0.0124, acc 0.253      0.0124, acc 0.248
rho                       1.473 [1.23, 1.79]     1.473 [1.23, 1.79], PSRF 1.013, ESS 7,452
beta                      2.144 [1.43, 3.21]     2.144 [1.43, 3.21], PSRF 1.002
sd log beta               0.247                  0.247 (ESS 42,070 vs 36,000)
level                     0.865, ESS 1,807       0.865, ESS 1,751
log K 90% coverage        95.8%                  95.7%;  mean Phi 69.57 / 69.59
Differences go both ways and are Monte Carlo size: as predicted (Sec. 6 of
the degeneracies notes), the whitened innovation is exactly N(0, I_r), so
move A has the same kernel as global pCN; E7 reproduces E5.  The adapted
steps agree to 4 digits because the adaptation moves on the grid
s_init * 1.12^k and both land on the same point.
Conclusion: the multiscale machinery is correct in the full sampler (prior
tests: raw fails, whitened passes; posterior: whitened = global).  It gives
no speed-up in its whitened single-innovation form; a speed-up would need
block (per-subdomain) updates, which is outside this study.

## 2026-09-30: 3D E3 curve (runs/e5_3d_2026-09, PR #52)
1024 realizations x 40 rho in [0.05, 5], r = 78, 4.9 min.  K* = 2.846 (2D
2.036).  f(rho) = ensemble Keff at beta = 1: rises to ~1.14 at rho ~1.6-2.1,
back to 1 at rho ~3, 0.70 at rho = 4.6; the infinite-medium 3D value
exp(rho^2/6) is followed only up to rho ~1 (1.18 at rho = 1; 1.45 at 1.5,
observed 1.14): the finite 16^3 plug (L/ell = 5) strongly damps the 3D
enhancement and then reverses it, as the degeneracies notes anticipated.
beta_bar(rho) therefore dips below K* (2.50 at rho = 1.5-2.1) before rising.
At rho_true: beta_bar = 2.507 vs beta_true 2.3 (+9%; 2D +5%), realization
band 5-95% [1.38, 5.57]; Cholesky vs KLE at the truth 3.6%.
Note for E5: this truth has |theta|^2 / r = 0.72 (2D: 1.27); through the
shell argument that pulls rho's posterior down somewhat -- watch rho's
coverage.
report_curve: the f(rho) reference is now dimension-aware (2D: 1; 3D:
exp(rho^2/6)); it previously read "Matheron 2D" for the 3D curve too.

## 2026-10-01: 3D study, E5 prior test, E1 and E5 at 2.0M solves (runs/e5_3d_2026-10, PRs #54, #55)
Settings as confirmed (16^3, ell 0.2, r = 78, 2,048 sensors, truth kle,
sigma_rel 2e-3); 64 chains each; E5 667k it. x 3 solves, E1 1M x 2.
- E5 prior test (likelihood off): every check equals direct draws (cov(theta)
  error 0.032 vs 0.032; spatial-mean sd 0.274 vs 0.275; pointwise variance
  ratio 0.99-1.02; w -0.042/0.955; xi_b 0.001/0.999).
- theta MPSRF crosses 1.2: E5 1.14M solves, E1 1.69M (1.5x).  Worst
  single-theta PSRF: E5 0.75M, E1 1.44M (1.9x).  Final MPSRF 1.104 / 1.159.
  In 3D both converge within the budget; E1's slowest components are again
  log beta (1.136), theta1 (1.127), theta10 (1.118).
- log beta: E5 PSRF 1.005, ESS 16,090; E1 PSRF 1.139, ESS 562 (29x).
  rho ESS 10,250 vs 1,971; level 1,938 vs 2,612 (theta-limited in both).
- E5 posterior: beta 2.50 [1.69, 3.66] covers 2.3; level 0.845 [0.74, 0.93]
  covers 0.833; log K pointwise 90% band covers 100% of cells.
  rho 1.26 [1.08, 1.48] does NOT cover 1.5 (z = -1.9).  E1 gives the same
  rho (mean of chain means 1.28), so this is the posterior, not the sampler.
  Cause: the amplitude is identified only by the prior's typicality of
  |theta|^2.  This truth has |theta|^2/r = 0.72 (about 1.75 sd below the
  chi^2_78 mean); the posterior keeps |theta|^2/r at 1.005, and since the
  data fix rho*theta, rho shrinks: 1.5 * sqrt(0.72) = 1.27.  By mode, the
  3D truth is rich in the leading (data-informed) modes (1.54 per mode in the
  first 10) and poor in the tail (0.54 beyond mode 40).  The 2D truth
  (|theta|^2/r = 1.28) carried its excess in the tail (2.32 per mode beyond
  40), which the posterior replaces with prior draws, so 2D rho was unbiased
  (1.47).  This is the "information floor" of the degeneracies notes: rho is
  only as good as the realization is prior-typical.
- Housekeeping: runs/e5_3d_2026-09 (E3 and the prior check, 21 files) was
  byte-identical to the copies in runs/e5_3d_2026-10 and is removed; the 3D
  study's export folder is e5_3d_2026-10.

## 2026-10-01: E8 block (subdomain) pCN for theta, implementation (PR, no cluster runs yet)
The advisor's subdomain idea, made exact.  brho/blockpcn.py; the
SoftCurveSampler's move A becomes a sweep (--theta-innovation block) or a
random choice (block_random) of block moves; every move has its own step.
- Local subspace of block k: generalized eigenproblem T_k^T T_k v =
  mu T^T T v (mu = fraction of the field energy of v inside the block), keep
  mu >= 0.9, QR.  Move: pCN on alpha = V_k^T theta, rest of theta fixed;
  preserves N(0, I) exactly, likelihood-only ratio, one solve.  Coarse move on
  the complement of the primal locals (needed to span R^r).  Cell-space
  conditioning is ruled out: with r = 57 the field inside a block given the
  outside has ~zero variance.
- 2D (r = 57): primal 9 dims per block (36), dual 3x3 [3,4,3,4,6,4,3,4,3]
  (34), coarse 21; ~1% of a move's field energy leaks outside its block.
  Reach of local moves (prior variance they can change / prior variance):
  primal 0.00-1.00 (zero on the x, y = 0.5 interfaces), primal + dual
  0.21-1.99.  At energy 0.8: primal 13, dual 40, coarse 5.
- 3D (r = 78): at 0.9 primal 4 per block, dual blocks 0-1 dims (empty blocks
  get no move); at 0.8 primal 7, dual 27 x 1, coarse 22.  3D needs 0.8.
- Likelihood-off test (run_block_prior_test.py, 32 chains x 4000 sweeps,
  s = 0.3): cov(theta) error 0.099 / 0.082 / 0.080 (coarse+primal / + dual /
  random) against 0.043 for as many direct draws; pointwise variance 0.95-1.05;
  no seams.  Started at exact prior draws, 15 sweeps of either schedule keep
  N(0, I) to the precision of direct draws (test).  With the likelihood off
  the lag-1 maps only count refreshes (sqrt(1 - s^2) per move).
- StepAdapter now adapts on acceptance per PROPOSAL (identical to the old
  rate when every move is proposed once per iteration, i.e. all earlier
  runs); checkpoints store acc_tot_prop.
- Smoke run (4 chains x 3000 it., 2D, likelihood on): the block steps adapt
  to 0.03-0.37 against E5's global theta step 0.0124; acceptance on target.
  Whether this beats E5 per PDE solve is the cluster run (125k it. x 16
  solves = 2.0M).

## 2026-10-01: 3D multiscale -- prior tests and E7 (runs/e5_3d_2026-10, PRs #57, #58); local-KLE tie fix
Pinned (Aidan): the multi-truth / simulation-based-calibration study of rho's
coverage (see the 3D entry above); revisit later.
Standalone pure-pCN test (16 x 40k it.), raw / whitened / normalized vs direct:
cov(theta) error 0.640 / 0.031 / 0.265 (0.022); theta variances 2.65-0.43 /
1.01-0.99 / 1.33-0.09; spatial-mean sd 0.201 / 0.275 / 0.000 (0.274;
Pereira's 3D plug 0.204 vs 0.276); field variance 0.737 / 0.879 / 1.000
(0.879); pointwise variance ratio 0.18-1.29 / 0.99-1.01 / 0.92-1.24.  Raw
fails about twice as badly as in 2D (8 subdomains, more interfaces).
Full E5 sampler, likelihood off, 64 x 150k: ms_raw cov error 0.616 (direct
0.032), spatial-mean sd 0.216 (0.275), pointwise 0.19-1.26, and it leaks into
the hyperparameters more than in 2D (xi_b sd 0.939, w mean -0.064);
ms_white equals direct draws on every check (0.032, 0.275, 0.98-1.01).
E7 (ms_white, 667k it.) vs E5: theta MPSRF < 1.2 at 1.08M vs 1.14M solves;
worst PSRF 0.65M vs 0.75M; rho 1.261 [1.08, 1.48] in both (the same
realization-driven miss); beta 2.49 [1.69, 3.64] vs 2.50 [1.69, 3.66]; level
0.846 vs 0.845; theta step 0.014 vs 0.0124 (one 1.12x adaptation step
apart).  E7 reproduces E5 in 3D, as in 2D.
Found: the local KLE truncation (95% energy) cut through a tied group of local
eigenvalues in 3D (each 8^3 subdomain is a cube; positions 12-16 tied, the
cut at 16), so which modes were kept depended on eigh's basis (machine,
threads), and Sigma_ms differed between runs that used the same global KLE:
0.130-3.44 (standalone test) vs 0.156-3.48 (sampler runs).  The whitened
innovation is exactly N(0, I) for whichever operator a run builds, so the
verdicts above (and E7) stand; only the raw operator's exact numbers were not
reproducible.  2D was not affected (its cut falls between distinct values).
Fix: multiscale.local_truncation keeps every mode tied with the last kept one
(the global KLE's rule), so the kept subspace and Sigma_ms are unique.  3D
now 17 modes per subdomain (p = 136, 96.5% local energy), Sigma_ms
0.157-3.48; 2D unchanged (17 each).  Test: rotating eigh's vectors inside
tied groups leaves Sigma_ms unchanged, and changes it under the old rule.
Local check of the corrected 3D standalone test: raw 0.646 / 0.201 /
0.18-1.31, whitened passes -- same conclusions.  Recommended: rerun the cheap
3D prior tests (standalone + ms_raw + ms_white) for reproducible numbers in
the paper; E7 need not be rerun (its kernel is global pCN in law).

## 2026-10-01: E8 block pCN at 2.0M solves (runs/e5_kle_2026-09/e5_soft_block, PRs #61, #62)
64 chains x 125k iterations x 16 solves (coarse + 4 primal + 9 dual block
moves, B, D); burn-in 10k, thin 25.  Prior tests passed first (full sampler:
cov(theta) error 0.027 vs 0.028 direct; pointwise variance 0.99-1.01).
- theta MPSRF crosses 1.2 at 0.94M solves (E5 1.26M, E7 1.20M): 1.33x.
  Not a lucky crossing: at equal solves E8's MPSRF is lower all along
  (0.75M 1.278 vs 1.345; 1.0M 1.185 vs 1.241; 1.5M 1.111 vs 1.167; 2.0M
  1.075 vs 1.123).  Worst single-theta PSRF crosses at the same cost
  (0.60M vs 0.60M): the slowest single mode does not gain.
- ESS at equal solves (E8 vs E5): log beta 102,500 vs 36,000 (2.8x); rho
  12,410 vs 7,095 (1.7x); level 2,903 vs 1,807 (1.6x; PSRF 1.010 vs 1.045);
  Phi 9,663 vs 4,573 (2.1x).
- Posterior identical to E5 to the reported digits: rho 1.472 [1.23, 1.79],
  beta 2.145 [1.43, 3.21], sd log beta 0.247; log K 90% coverage 96%.
- Adapted steps: coarse 0.025, primal 0.031-0.095, dual 0.048-0.30 (global
  pCN in E5: 0.0124); every move at its 25% target.  Per-block tuning is
  what buys the gain: information is uneven across the domain.
- Caveat: one run per sampler; E5 vs E7 (same kernel) differ by ~5% in the
  crossing, so the 1.33x is well outside run-to-run noise, but a replicate
  would firm it up.

## 2026-10-01: E8 without the coarse move, setup (no runs yet)
- Question (Aidan): does the coarse move cost more than it gives?  It takes
  1 of 16 solves per iteration, adapted to a step of 0.025, and supplies about
  2% of the per-iteration refresh of theta.
- Without it, primal + dual still span R^57 in 2D (irreducible), so the
  sampler stays exact.  But two theta-directions are barely reached: the
  refresh weight (eigenvalues of sum_j V_j V_j^T) drops to 0.002-0.008 against
  a median of 1.1.  A 2-cell halo on the dual blocks lifts the minimum to 0.17
  (dual dims 3, 6, 3, 6, 13, ...); also loosening the dual energy to 0.8 lifts
  it to 0.61.
- New options: --block-coarse 0 (refused if the locals do not span R^r),
  --block-dual-energy, --block-dual-halo, and --exp-tag (TAG in the sbatch)
  for a separate run folder.  Runs: E8a (no coarse) and E8b (no coarse + dual
  halo 0.0625), 133,400 iterations x 15 solves = 2.0M.


## 2026-10-02: scaling study, 64x64, ell = 0.05, r = 208 (runs/cluster_l005, PR #65)
E3, then E5, E8 2x2 (2x2 primal + 3x3 dual) and E8 3x3 (3x3 primal + 4x4
dual), 64 chains each at 2.0M solves (3 / 16 / 28 solves per iteration).
Block prior tests (likelihood off) pass for both layouts (pointwise variance
0.93-1.06 at 4000 sweeps; cov error 0.15-0.19 vs 0.08 direct, autocorrelation).
- theta MPSRF first below 1.2: E5 1.14M, E8 2x2 0.67M (1.69x), E8 3x3 1.03M
  (1.11x).  Below 1.15: 1.44M / 0.91M (1.58x) / 1.29M.  Below 1.10: E5 never
  (final 1.108), 2x2 1.26M, 3x3 1.78M.  At equal solves (E5 / 2x2 / 3x3):
  0.75M 1.315 / 1.177 / 1.291; 1.0M 1.231 / 1.129 / 1.208; 2.0M 1.108 /
  1.063 / 1.089.  Worst single-theta PSRF below 1.2: 0.39M / 0.36M / 0.49M.
- ESS at equal solves (E5 / 2x2 / 3x3): log beta 39,360 / 106,700 / 116,500;
  rho 9,715 / 14,120 / 11,650; level 3,760 / 8,205 / 9,079.
- Same posterior in all three: beta 2.25 [1.87, 2.70] (truth 2.3), level
  0.833 [0.76, 0.90] (truth 0.832), log K 90% coverage 90%.
- Gain of 2x2 over E5 grew from 1.33x (r = 57) to about 1.6-1.7x (r = 208).
  3x3 is better than E5 but worse than 2x2: more blocks did NOT help.  Its
  coarse move holds 63 of 208 directions (29% of the prior variance) at a
  small step (0.039), and several small dual blocks adapted to very large
  steps (up to the 0.95 cap: nearly prior-like, so each of those solves buys
  little).  28 solves per iteration spent evenly on blocks of very different
  value.
- rho = 1.204 [1.05, 1.38] misses 1.5 (z = -2.9) in all three samplers, so it
  is the posterior, not the sampling.  Not the 3D explanation: this truth has
  |theta|^2/r = 0.96 (predicts rho ~ 1.47).  The soft curve prior is not the
  cause either (truth at z = +0.41; the curve rises with rho, so it would push
  rho up).  The posterior mean Phi is 108 against a noise floor of 49 (2D
  main study: 69.5 vs 51.7), which points to tension between the data and the
  prior for this realization.  Open; needs a per-mode check of the posterior
  rho*theta against 1.5*theta_true (chains on the cluster).  Another case for
  the pinned multi-truth / SBC study.
- report_mpsrf: crossing marks now take the curve's colour, E8 labels name the
  block layout, distinct colours for E5 / E8 2x2 / E8 3x3 (rerun the report).

## 2026-10-02: housekeeping (scaling study)
- runs/cluster_1005 (a typo of cluster_l005, PR #67) was a byte-identical copy
  of runs/cluster_l005 apart from the redrawn comparison figure (PR #68);
  removed.  The scaling study lives in runs/cluster_l005 only.
- On the cluster the sparse clone had removed the study's committed files
  (manifests, frozen kle/truth/curve, figures) after the results commit, leaving
  only the git-ignored chains; `git sparse-checkout add runs/cluster_l005`
  restored them.  Warning added to cluster/README.md.
- report_mpsrf: smaller legend when the labels are long (the E8 labels now name
  the block layout and ran off the figure).

## 2026-10-02: questions on the r = 208 study, answered with the linearized posterior
Gaussian approximation at the truth (finite-difference Jacobian, 2r + 1 solves).
- Higher misfit (Phi 108 vs floor 49): each data-informed direction adds ~1/2
  to the posterior mean of Phi.  Effective number of informed directions 46
  (r = 57) vs 97 (r = 208).  Linear prediction of the posterior mean Phi: 70.1
  vs MCMC 69.5 (r = 57), 106.7 vs 108.3 (r = 208).  Not a worse fit.
- rho miss: rho is pinned by the prior's typicality in the DATA-INFORMED
  directions (eigenvectors of the Gauss-Newton Hessian, not the leading KLE
  modes).  The truth's energy there is 0.96 (r = 57) and 0.66 (r = 208), the
  0.3rd prior percentile.  Prediction rho = 1.5 sqrt(energy): 1.468 / 1.216
  against MCMC medians 1.473 / 1.204.  The posterior is right; the truth is a
  1-in-300 draw.
- Block layouts on the Gaussian surrogate (beta, rho fixed; 24 chains x 200k
  theta-solves; tuned steps match the cluster's): median IACT per theta-solve
  global 13.6k (13.6k with another seed), 2x2 13.0k, 3x3 12.4k, 3x3 with
  visits weighted ~1/s^2 12.3k.  Per theta-solve the layouts are equivalent and
  weighted visiting adds nothing.  Hypothesis: E8's gain is the budget split
  (theta share 33% in E5, 88% in E8 2x2, 93% in 3x3); 3x3 updates beta / rho /
  level too rarely.  The earlier explanation (per-block steps exploit uneven
  information) is NOT supported.  Control: E5 with --theta-repeat k (this PR).
- Truth screening (reports/linearized/screen.py, seeds 2000-2099): at r = 208
  the original seed 2026 is the most atypical of 101 (informed energy 0.66,
  0.3rd percentile).  Representative: 2074 (0.99, 49.5th; predicted rho 1.49).
  Stubs: 2063 (0.82, 9.8th), 2086 (1.22, 93.4th).  At r = 57 seed 2026 is
  already typical (45th percentile).  The analysis scripts are in
  reports/linearized/ (lin.py, sim.py, visit.py, screen.py).


## 2026-10-03: control for E8 (theta-repeat) and the scaling study on new truths
**Control** (main 2D study, r = 57, 64 chains, 2.0M solves; runs/e5_kle_2026-09,
e5_soft_a4 / a7 / a14 = E5 with move A repeated 4 / 7 / 14 times per iteration):

| solves to theta MPSRF < | E5 | E5 x4 | E5 x7 | E5 x14 | E8 2x2 |
|---|---|---|---|---|---|
| 1.2  | 1.26M | 0.71M | 0.63M | **0.61M** | 0.95M |
| 1.15 | 1.65M | 0.87M | 0.76M | **0.71M** | 1.12M |
| 1.1  | never | 1.17M | 1.04M | **0.96M** | 1.58M |
| final (2.0M) | 1.123 | 1.047 | 1.043 | **1.039** | 1.075 |

- E8's speed-up is entirely the budget split, and then some: E5 x14 spends
  the same theta share as E8 2x2 (14 of 16 solves) and converges 1.55x faster
  than E8, 2.1x faster than E5.  Diminishing returns past k = 7.
- Worst single-theta PSRF below 1.2: E5 0.60M, x4 0.48M, x7 0.38M, x14 0.43M,
  E8 0.60M.
- ESS (rho / log beta / level): E5 7.1k / 36k / 1.8k; x14 11.8k / 66k / 3.3k;
  E8 12.4k / 103k / 2.9k.  Block moves still mix log beta best.
- Posterior unchanged (rho 1.473-1.478 [1.23, 1.79] in all).
- Conclusion: block pCN is exact but not faster than global pCN; the lever
  is how many theta moves are made per round of B, C, D.  The Gaussian
  surrogate predicted this (equal efficiency per theta-solve).
- Fairness: E1 must get the same knob (theta moves repeated) before the final
  E1 vs E5 comparison.

**Scaling study on new truths** (64x64, ell 0.05, r = 208):
- Seed 2074, E8 2x2 / 3x3 at 2.0M; E5 stopped at 1.59M of 2.0M (time limit,
  no report yet; resume).  theta MPSRF < 1.2: E5 1.53M, E8 2x2 0.91M, 3x3 1.30M.
- rho, all low: seed 2074 1.34 [1.19, 1.53] (covers), stubs 2063 1.24
  [1.09, 1.40] and 2086 1.28 [1.13, 1.47] (E5 at 0.5M; miss), and seed 2026
  1.20.  beta and the level are covered in all.
- The truth screen of 2026-10-02 was wrong: it reused the Jacobian of truth
  2026.  With each truth's own Jacobian the linear prediction tracks the MCMC
  (rho 1.42 / 1.28 / 1.33 vs 1.34 / 1.24 / 1.28; Phi within 1%).
- Over 30 truths with their own Jacobians (reports/linearized/truth_energy.py)
  the informed energy averages 0.77 (sd 0.09) for our "kle" truths and 0.79
  (sd 0.15) for exact prior draws ("kle_raw"): the data are most informative
  in directions where the truth itself has little energy.  Predicted rho
  ~1.32 on average.  At r = 208 the posterior of rho is biased low for a fixed
  rho* = 1.5 whatever the truth; not bad luck.  An SBC study (rho drawn from
  its prior) is now needed to say whether the posterior is calibrated.
- **Why rho is low: the tempered likelihood, not prior shrinkage** (same day;
  reports/linearized/calib_linear.py, exact 1-D posterior of rho in the
  linearized hierarchical model, 400 truths per rho*, SBC with 1000 draws).
  With noise matched to the likelihood, rho is calibrated at every rho*
  (90% coverage 88-93%, bias within 2%, SBC uniform).  With the likelihood as
  run (relative, sigma_rel = 2e-3, which assumes a sensor noise 2.2x (r = 57)
  / 4.6x (r = 208) the actual one, kappa = w sigma_p^2 = 0.20 / 0.048), rho is
  biased low at EVERY rho*: r = 208 -12% to -20%, coverage 31-43%, SBC 37%;
  r = 57 -5% to -10%, coverage 83-86%.  Overstated noise makes the model
  assign too little of the data's variance to the signal (rho^2).  Predicts
  the MCMC: typical median 1.27 at rho* = 1.5, r = 208 (MCMC truths: 1.20,
  1.24, 1.28, 1.34); probably also most of the 3D miss (rho 1.26, 2048
  sensors).  beta and the level are pinned directly by the data: unaffected.
  Confirmation: --likelihood absolute on r = 208, seed 2026 (predicted rho
  ~1.5).

## 2026-10-03 - Learned noise level (`--learn-noise 1`, move E)

- Option 2 of the likelihood fix: keep the relative likelihood, treat
  s2 = sigma_rel^2 as unknown with an inverse-gamma prior IG(a0, b0)
  (default a0 = 2, b0 = a0 x configured sigma_rel^2) and draw it exactly from
  IG(a0 + n_obs/2, b0 + sigma_rel_cfg^2 Phi_cfg) once per iteration (move E,
  after D).  No PDE solve: Phi at the configured sigma_rel is already known,
  and every other move's misfit is rescaled by sigma_rel_cfg^2 / s2.
  K_eff term unchanged.  Prior test: s2 drawn from its prior.
- Check: tests/test_core.py::test_learned_noise_level (32x32, start at truth):
  sigma_rel settles within 0.7-1.5x the matched value sigma_p / |d|.  All 55
  tests pass.  report_soft adds a "sigma_rel (learned)" row (truth column =
  matched value).
- Expected cost: the posterior sharpens to the matched noise level.  On the
  r = 57 Gaussian surrogate (reports/linearized) the global pCN step drops
  0.0124 -> 0.0050 but the IACT per theta-solve only rises 5.7k -> 6.2k
  (median; max 16.4k -> 18.6k): about 10% slower mixing, no extra solves.
- Runs: cluster/README.md "Learned noise level" (r = 57 and r = 208, A x7).

## 2026-10-03 - E1 gets theta-repeat; seed 2074 E5 completed

- `--theta-repeat k` for E1 blocked (`brho/naive.py`): move A k times per
  (xi_b, xi_r) move, 1 + k solves per iteration, run folder e1_blocked_<TAG>
  (`--exp-tag`).  k = 1 is the original path.  The global move refuses k > 1.
  Reports (report_e1, report_mpsrf) count the solves from the chain files.
  Test: tests/test_naive.py::test_theta_repeat (resume exact, solves, refusal).
  Why: the paper's efficiency claim is E5 x k vs E5; the reviewer's question
  "did E1 get the same knob?" needs E1 x k.  Command: cluster/README.md.
- Seed 2074 E5 (runs/cluster_l005_s2074, PR #79) completed to 2.0M solves:
  theta MPSRF < 1.2 at 1.53M solves (final 1.15); E8 2x2 0.91M, 3x3 1.30M.
  Posterior identical in all three: rho 1.34 [1.19, 1.53] (truth 1.5,
  covered), beta 2.52 [2.06, 3.10] (2.3), level 0.90 [0.82, 0.96] (0.83).
  rho matches the tempered-likelihood prediction for this truth (1.33).

## 2026-10-04 - Learned noise level (r = 57, r = 208) and E1 x7 (PR #82)

- Learned sigma_rel (`--learn-noise 1`, A x7, 64 chains, 2.0M solves):
  - r = 57 (runs/e5_kle_2026-09, e5_soft_a7_noise): sigma_rel 8.72e-4
    [8.26e-4, 9.22e-4] vs matched 8.98e-4.  rho 1.64 [1.40, 1.96] (1.5),
    beta 1.95 [1.26, 2.99] (2.3), level 0.833 [0.72, 0.90] (0.835).  Phi at
    the configured sigma 46.9 vs floor 51.7 -> d_eff about 47 of 57 (as
    E[Phi] = floor - kappa d_eff / 2 predicts).  logK 90% coverage 87%.
  - r = 208, seed 2026 (runs/cluster_l005): sigma_rel 4.48e-4 [4.36e-4,
    4.60e-4] vs matched 4.38e-4.  rho 1.445 [1.31, 1.60] (1.5; fixed sigma
    gave 1.20 [1.05, 1.38], missed), beta 2.29 [1.84, 2.85] (2.3), level
    0.854 [0.79, 0.90] (0.832).  logK 90% coverage 88%.
  - Prediction confirmed: the data recover the sensor noise to 2-3% and the
    rho bias disappears at both resolutions.
- Cost: much larger than the Gaussian-surrogate estimate (about 10%).
  - theta MPSRF < 1.2: r = 57 at 1.78M solves (A x7 with fixed sigma: 0.63M,
    2.8x); r = 208 not reached at 2.0M (final 1.67; E5 fixed sigma 1.14M).
  - Move A step 0.0124 -> 0.0050 (r = 57; surrogate predicted exactly this)
    and 0.0245 -> 0.0050 (r = 208).  Lag is spread over theta, not along the
    constant-field direction.
  - Why the surrogate missed it: in the linearized model with beta, rho fixed,
    scaling the likelihood weight w cancels out of the IACT of informed
    directions.  In the full posterior the widths of rho and log beta are set
    by the prior (rho sd 0.17 in both runs at r = 57) while the theta step
    shrinks like 1/sqrt(w), so the theta directions coupled to them slow down
    by up to w-fold.  Hypothesis; testable with a surrogate that includes rho.
  - Next: extend the r = 208 run (experiments/extend_run.py) to 4-6M solves.
- E1 with theta-repeat 7 (runs/e5_kle_2026-09, e1_blocked_a7, 2.0M solves):
  WORSE than plain E1.  theta MPSRF final 1.42 (E1: 1.21); log beta PSRF
  1.41 (1.21), spread of chain means / prior sd 0.31 (0.19); rho and level
  unchanged.  E1's bottleneck is the beta ridge, moved only by block B, and
  theta-repeat cuts B's share of the solves from 1/2 to 1/8.  E5 removes that
  ridge (soft curve prior, moves C and D), which is why the same knob gives
  E5 a 2x gain.  For the paper: theta-repeat pays only once the
  non-identifiability is fixed.

## 2026-10-04 - E9: scale-block pCN for theta (`--theta-innovation scale`)

- Move A on blocks of KLE modes by index (brho/scaleblocks.py): default
  modes 1-20, 21-60, 61-r (`--scale-edges 20,60`; edges >= r dropped, so r = 57
  gets 1-20, 21-57); one block per theta move, drawn with fixed probabilities
  (`--scale-probs`, default equal), each block with its own adapted step;
  combines with `--theta-repeat` (2 + k solves).  Exactly prior-preserving
  (pCN on independent coordinates of N(0, I)); gradient-free; blocks fixed by
  the prior alone.
- Why: data informativeness falls steeply with KLE index (r = 208 surrogate:
  mean diag H 879 for modes 1-20, 2.3 for 151-208), so scale blocks separate
  stiff from soft directions; surrogate gain 1.7-1.8x on the slowest
  direction (reports/linearized/spectral_split*.py, PR #84).  Target: the slow
  learned-noise runs (rho build-up in the fine-scale modes under move A's
  0.005 step).
- Test: tests/test_core.py::test_scale_blocks (block parsing, proposal
  touches one block only, step slots, 2 + k solves, prior preserved).  All 57
  tests pass; smoke run through setup, chains, report_soft, report_mpsrf.
- Runs: cluster/README.md "Scale-block pCN with learned noise" (r = 57 and
  r = 208, theta-repeat 7, 2.0M solves, same budget as the a7_noise runs).

## 2026-10-05 - MPSRF curve: running sums instead of recomputing every window

- report_mpsrf stalled on the extended r = 208 a7_noise run (1325 curve
  points, about 20k kept samples per chain, dim 208): the curve rebuilt the
  full within-chain covariance at every point, cost ~ points x samples x dim^2.
- brho/mpsrf.mpsrf_curve now updates per-chain sums and one pooled sum of
  outer products with only the samples each point adds (the windows are
  nested), so the samples are read once; each point then costs one 208 x 208
  solve and eigen-decomposition.  Samples are shifted by each chain's first
  window sample for conditioning (the shift cancels in the within-chain
  covariances and is added back to the chain means).
- Same numbers as before: equal to the direct computation to 1e-15
  (mpsrf_curve_direct kept as the reference; tests/test_naive.py::
  test_mpsrf_curve_incremental_matches_direct).  7.5x faster at 266 points,
  and the gap grows linearly with the run length.

## 2026-10-05 - E10: log beta collapsed into moves A and B (`--collapse-beta 1`)

- Physics: with a prescribed inflow flux and zero outflow pressure,
  p(beta K) = p(K) / beta exactly (checked to 3e-14).  For fixed (theta, rho)
  the misfit is Phi(lb) = w/2 |d - e^{-lb} g|^2, g = pressures at beta = 1,
  available from the current solve.
- Move: propose theta' (A: global / multiscale / scale block) or w' (B) as
  before, solve once, propose lb' ~ q = Laplace approximation of
  exp(-c Phi(lb)) N(lb; m(rho), s(rho)^2) given the new pressures, accept
  with the joint MH ratio (incl. q(lb | current) / q(lb' | new)).  Exact for
  any q; no extra solve.  Not for block pCN (E8).
- Tests (tests/test_core.py::test_collapse_beta_exact): closed form equals a
  solve; with theta, w fixed the move samples the exact 1-D conditional
  (quadrature) with the Laplace q (acceptance > 0.9) and with a deliberately
  wrong q; prior preserved with scale blocks + theta-repeat; state stays
  consistent with a fresh solve under learned noise.  All 59 tests pass.
- Real-PDE check (16x16 test problem, learned noise, theta-repeat 3): move A's
  adapted step 0.0195 -> 0.0307 (1.6x; about 2.5x in s^2); move B unchanged
  (a rho change alters the pressure shape, not only its magnitude).
  Surrogate (r = 208): step 2.0x, IACT 2.0x.
- Runs: cluster/README.md "E10" (r = 57 to 4.0M, r = 208 to 6.0M solves, with
  scale blocks, theta-repeat 7, learned noise).
## 2026-10-05 - E9 scale-block pCN with learned noise: results (PR #88)

- Same budget and theta share as a7_noise (theta-repeat 7, 2.0M solves).
- r = 57: theta MPSRF < 1.2 at 1.77M solves (a7_noise 1.78M); no gain.
  Mid-run E9 is behind (equal-quality ratio 0.77-0.93), even at the end.
  Hyperparameters mix better: ESS rho 13.1k (a7_noise 8.8k), log beta 46k
  (23k), sigma_rel 90k (47k); level unchanged (948 vs 931).
- r = 208, seed 2026: not converged at 2.0M (final 1.465; a7_noise 1.674 at
  2.0M, reaching 1.465 only at 2.76M): about 1.4x.  Worst single component
  PSRF slightly worse (1.255 vs 1.206).  a7_noise extended to 6.0M crosses
  1.2 at 5.95M (final 1.198).
- Posterior identical to a7_noise: r = 57 rho 1.65 [1.40, 1.97], sigma_rel
  8.72e-4; r = 208 rho 1.457 [1.32, 1.61], sigma_rel 4.47e-4.
- Steps: fine-scale blocks 0.0156 (r = 57) and 0.0124 / 0.0156 (r = 208), 3x
  the global 0.005, as intended; the large-scale block (modes 1-20) stays at
  0.005 and is now visited 1/2 (r = 57) or 1/3 (r = 208) of the theta moves,
  so the large-scale modes, which carry the level (the slowest quantity,
  level ESS about 950), get fewer moves.  Net: no gain where those dominate.
- Root cause of the large-scale stiffness (reports/linearized/collapse_level.py):
  p(beta K) = p(K) / beta exactly, and 75% of trace(H) is the single
  pressure-magnitude direction.  Integrating log beta out of each theta move
  (closed form, no solve) doubles the global pCN step and halves the IACT in
  the surrogate (2.0x on the slowest direction).  Next: implement it.


## 2026-10-05 - E10 first run (r = 57): 13 of 64 chains frozen; fix (lb slice refresh)

- runs/cluster_kle/.../e5_soft_scale_noise_collapse (PR #91), 4.0M solves:
  theta MPSRF final 10.6, level PSRF 10.4.  About 13 chains froze during
  burn-in at Phi 5e3-1.1e5 (config scale; the healthy chains sit at 47) with
  learned sigma_rel up to 0.03 and the level at 1.2-3.4 (truth 0.83): log K
  too high, predicted pressures too small.  Moves A and B never accepted
  again in those chains (their steps adapted to the 1e-3 floor); only C, D
  and E moved them.  The posterior summaries of this run are not usable.
- Cause: the joint move proposes lb' from a Laplace (Gaussian) approximation
  q of its conditional.  Above the optimum Phi(lb) = w/2 |d - e^{-lb} g|^2
  saturates at w |d|^2 / 2 (1/(2 sigma_rel^2) = 1.25e5: the frozen chains'
  ceiling), so the conditional has a plateau but q has Gaussian tails: with
  lb more than ~0.5 above its optimum, q(lb | .) in the reverse ratio is ~0
  and every joint move is rejected.  The chain is still exact, but trapped.
  Reproduced on the 16x16 test problem: start lb_hat + 0.5 ... + 4: 0 of 300
  joint moves accepted; start lb_hat - 1 or lb_hat: 96%.  The exactness test
  of PR #90 started at lb_hat, so it never saw this.
- Fix: before move A, an exact slice-sampling update of lb at fixed (theta,
  w) from exp(-c Phi(lb)) p(lb | rho), closed form, no PDE solve (Neal 2003,
  doubling + shrinkage with the acceptance test; bracket width 2/sqrt(P)
  from (g, rho, c), never from lb).  Slice sampling has no proposal density
  that can vanish.  Same starts: 286-292 of 300 joint moves accepted.
- Test test_collapse_beta_slice_refresh: draws match the exact conditional
  (quadrature) from lb_hat and from lb_hat + 3; the trap (0 of 200) and its
  release after one refresh (> 100 of 200).  60 tests pass.
- Reruns: TAG noise_collapse2 (cluster/README.md "E10").  The r = 208
  noise_collapse run has the same flaw: stop it rather than resume.

## 2026-10-05 - housekeeping: one folder for the 2D study

- PR #91 committed `runs/cluster_kle` (the live 2D study) for the first time.
  It is a superset of the old export `runs/e5_kle_2026-09`; the only
  differences were the MPSRF summaries and comparison figures, recomputed with
  the incremental MPSRF code (PR #87).  `runs/e3_kle_2026-09` and
  `runs/e5_prior_test_kle_2026-09` were byte-identical copies of files in it.
- Removed those three folders (about 38 MB).  `runs/cluster_kle` stays: the
  cluster's sparse checkout reads the frozen kle / truth / curve inputs from
  it, so deleting it would break the runs.
- Repointed reports/linearized (lin.py, screen.py, da_eval.py, da_test.py) and
  the README; `runs/cluster_kle/STUDY.md` lists the runs and their status and
  says what to do with old references to `e5_kle_2026-09`.

## 2026-10-05 - β upgrade: post-processing of 3-move (E4) runs, no PDE solves

- Decision (Aidan): the current project keeps the 3-move hard-curve sampler;
  the soft sampler, learned noise and derived samplers move to a later paper.
  beta coverage comes from post-processing the E4 output.
- brho/beta_upgrade.py, reports/report_beta_upgrade.py.  For each saved
  (rho, theta): delta ~ N(mu, 1/P), P = |c|^2/rho^2 + 1/s(rho)^2,
  mu = (theta . c / rho) / P; log beta = log beta_bar(rho) + delta,
  theta' = theta - (delta/rho) c, so log K is unchanged (up to the 3.4% of the
  constant field outside the KLE span).  Importance weight
  w = exp(a^2/(2 rho^2 P)) / (s sqrt(P)) makes it exact for the model with the
  curve scatter restored.  Derivation in the module docstring.
- Test test_beta_upgrade_level_swap_exact (likelihood off: theta', xi_b, rho
  laws; log K unchanged when T c = 1; detects a dropped weight or a sign error).
  61 tests pass.
- Local validation (not for publication): E4 on the cluster_kle truth (kle,
  sigma_rel 2e-3), 8 chains x 100k iterations (300k solves each), 36,000 kept
  samples:

  | | beta | 90% interval | covers 2.3 |
  |---|---|---|---|
  | hard curve | 2.20 | [2.14, 2.29] | no |
  | upgraded | 2.21 | [1.48, 3.28] | yes |
  | E5 reference (cluster, 64 chains) | 2.14 | [1.43, 3.21] | yes |

  sd(log beta) 0.021 -> 0.242 (E5 0.247).  rho 1.44 [1.21, 1.73] and the
  level 0.870 unchanged (max level shift 1.7e-3).  Weight ESS 99.9%
  (sd log w 0.03): the weights are negligible here, because the data pin
  a = theta . c given rho.  Re-solving 200 upgraded samples changes Phi by
  0.03 +- 0.30 (posterior Phi sd ~ 7): the KLE-span residual is harmless.
  Freezing at one sample (the highest-posterior one, rho 1.92) gives
  2.36 [1.39, 3.98]: covers, but wider and dependent on which sample;
  per-sample is as cheap and preferred.
- To publish: run E4 on runs/cluster_kle (cheat sheet), then the report.

## 2026-10-06 - E4 (3-move) with sigma_rel matched, cluster_kle truth (PR #95)

- 64 chains, sigma_rel = 8.98e-4 (= sigma_p / ||d||, the matched value), but
  150k iterations (450k solves, burn 30k, thin 100), not the planned 667k:
  the job got `--n-total 150000` (an exported E4_ARGS, presumably).
- Not converged: theta MPSRF 2.86, worst PSRF 2.0 (56 of 57 above 1.2); level
  PSRF 1.43.  Phi reaches the noise floor (256) only around 60-75k
  iterations, after the 30k burn-in.  rho and beta PSRF 1.05.
- Posterior so far: rho 1.54 [1.31, 1.82] (truth 1.5, z = 0.33; with 2e-3 the
  r = 57 rho was biased 5-10% low); level 0.866 [0.78, 0.92] (0.835); log K
  90% coverage 88.6%; mean Phi 243 vs floor 256.
- beta: hard curve 2.23 [2.165, 2.33] (covers, at the upper edge, sd 0.05);
  upgraded 2.13 [1.39, 3.25], sd log beta 0.259 (per-sample theory 0.253);
  weight ESS 99.9% again; re-solving 200 samples changes Phi by 0.12 +- 1.07
  (posterior Phi sd 10).
- Next: extend to 667k iterations (2.0M solves) with experiments/extend_run.py
  and RESUME=1, then rerun report_sampler and report_beta_upgrade.

## 2026-10-06 - E4 (3-move) at sigma_rel 2e-3, 2.0M solves: converged; beta upgrade (PR #97)

- runs/cluster_kle_sig2e3 (store and E3 curve copied from cluster_kle: same KLE
  basis, curve and kle truth).  64 chains, 667k iterations (150k first, then
  extend_run.py: the cluster's E4_ARGS had overridden the command line),
  burn 30k, thin 100, 407,680 kept samples.
- theta MPSRF < 1.2 at iteration 390,807 (1.17M solves), final 1.116; worst
  single-theta PSRF 1.064; level PSRF 1.03.
- rho 1.469 [1.229, 1.783] (truth 1.5, z = -0.10): no visible low bias on this
  truth at 2e-3 (the linearized prediction was -5 to -10%; seed 2026 at
  r = 57 sits at the mild end).  level 0.867 [0.754, 0.942] (0.835).  log K 90%
  coverage 94.6%; mean Phi 69.6 vs floor 51.7 (tempered likelihood).
- beta: hard curve 2.208 [2.146, 2.317] (covers at the upper edge, sd 0.054);
  upgraded 2.175 [1.442, 3.264], sd log beta 0.249 (per-sample theory median
  0.240); weight ESS 99.8%; re-solving 200 samples: dPhi 0.004 +- 0.42.

## 2026-10-18 - External Darcy solver on Juno: validation and pilot for the 3D beta(rho) curve

- New (this branch): `brho/darcy_external.py` (driver for a solver kept outside the repo, contract in
  `external/README.md`), `brho/multiscale_mat.py` (multiscale whitened fields from the `.mat`
  matrices), `brho/curvefit.py` (even polynomials of degree 2, 4, 6 and PCHIP of mean log K_eff,
  leave-one-out errors), `experiments/run_external_curve.py`, `cluster/slurm/node_e3_external.sbatch`.
  Tested against a mock solver (`tests/test_external.py`); the numbers below were produced on Juno with
  the same code before it was moved into the package, so a short pilot of the repo version is still to
  be run there.
- Problem: 38x38x45, ell = 2 cells, cylinder plug (49,140 of 64,980 cells active), flux boundary
  7.6313e-6 m/s on the bottom face, pressure on the top, mu = 1e-3 Pa s. Solver: darcy_solver (C + PETSc
  3.18.1 module, CG + GAMG, rtol 1e-8), one MPI rank per solve, 64 solves at a time on one node.
- Solver self-check (Juno): uniform K0 gives Keff/K0 = 1.000000; Keff(3.7 K)/Keff(K) = 3.700000;
  reference field Keff = 1.0360e-13 against K* = 1.0360e-13 from the observed 0.480757 psi (ratio
  1.0000). Kexp = 1.036016e-13 m^2.
- Fields: the 12 subdomain files (500 local modes each) with the SP1 whitening operator (4699 modes,
  matches PHI; the SP2 file has 5313 and does not). Mean per-draw std 0.967, neighbour correlations
  0.88 / 0.88 / 0.88 along x / y / z against 0.89 / 0.89 / 0.88 for log Kref: same smoothness, cell
  ordering consistent. The 3% variance deficit is the truncated basis; the curve and the sampler must
  use the same operator so that rho means the same in both.
- Pilot (64 realizations x 6 rho, 0 failed solves, 14 s on 64 cores). Mean log(Keff/K0) (se):
  0.0002 (3e-4) at rho 0.05, 0.099 (0.007) at 1.04, 0.256 (0.016) at 2.03, -0.285 (0.066) at 3.02,
  -2.14 (0.14) at 4.01, -4.53 (0.22) at 5.0. c0 = 0 within 3e-4 in every fit. A pure quadratic does
  not fit (chi2/dof 286); degree 6 gives a = 0.128, close to the 0.1269 of the production
  beta = 1.84e-14 exp(-0.1269 rho^2) at small rho.
- Finding: for rho above about 3, log Keff is controlled by the inlet face. The boundary condition
  imposes the same flux in every bottom-face cell, so the face-average inlet pressure is dominated by the
  lowest-permeability cells. On the 6 saved fields, log Keff correlates 0.96 / 0.99 / 0.99 (rho = 3, 4, 5)
  with the log of the harmonic-mean permeability of the inlet face, against -0.33 to 0.37 for the outlet
  face (control); the offset is about 4 (ln 90 = 4.5 expected from Lz / (dz/2)). The drop of h(rho) is
  therefore a property of this flux-boundary model, not a solver artifact; it matters if the experiment
  injects differently (nozzle, injection mask).
- Solver cost: 0.5 s and 43 iterations for the uniform field; one solve at large rho took 661
  iterations and 3.1 s (CG + GAMG).
- Pre-existing, unrelated: `tests/test_core.py::test_collapse_beta_slice_refresh` fails on `main` in the
  environment used here (checked on a clean checkout).
- Next: tolerance check (`--rtol 1e-11`, `compare_external_runs.py`), then the full study (2048
  realizations x 40 rho; SE of the mean log Keff at rho = 5 is 0.038 at 2048); keep the PCHIP table as the
  baseline for the sampler and compare with the polynomials by leave-one-out error.

## 2026-10-18 - External solver: GAMG breaks down at large rho; Jacobi-preconditioned CG used (PR #121)

- Repo pilot on Juno (64 realizations x 6 rho, seed 99, same code path as the first pilot): the fields are
  bit-identical to the flat-script pilot and the solver command is identical, but 41 of 384 solves fail
  with `DIVERGED_INDEFINITE_PC` after 5-11 iterations (CG + GAMG): 4 of 64 at rho = 4.01, 37 of 64 at
  rho = 5, none below. The failure is deterministic. The first pilot's driver did not check the KSP reason
  and accepted these stopped iterates (some with a negative pressure drop) as Keff values, so large-rho
  numbers from that pilot are unreliable. Where GAMG converged, both pilots agree exactly.
- Fix: `PETSC_OPTIONS="-pc_type jacobi -ksp_max_it 100000"` (default in the sbatch). Pilot with Jacobi:
  0 failures; agrees with GAMG to <= 6.5e-8 on all solves where GAMG converged (rho 0.05-5); on the 41
  diverged solves the Jacobi/old-recorded ratio has median 0.91 (rho = 4.01) and 0.98 (rho = 5.00).
  Example (one rho = 5 field): GAMG stops with drop 9085 Pa, Jacobi converges to 16240 Pa (3636 it, 1.4 s).
- Code: runs with failed solves are saved (NaN) and their fits skipped instead of crashing in `collect()`;
  parts with a different rho grid are refused; Recovery notes in `external/README.md`.
- Open: tolerance check (`--rtol 1e-11`), then the full 2048 x 40 study.

## 2026-10-19 - 3D beta(rho) curve with the external Darcy solver (Juno): `runs/juno_external_2026-10/`

- Command: `BRHO_ROOT=$HOME/scratch/brho_runs sbatch --time=02:00:00 cluster/slurm/node_e3_external.sbatch` (2048 realizations x 40 rho in [0.05, 5], seed 99, rtol 1e-8, `-pc_type jacobi -ksp_max_it 100000`, 38x38x45 problem, SP1 whitening, Kexp = 1.036016e-13 m^2).
- Result: 0 failed solves. Even polynomials fit poorly (chi2/dof 5413 / 138 / 87 for degrees 2 / 4 / 6; leave-one-out error 84 / 11 / 13 standard errors); PCHIP of mean log Keff predicts held-out points to 0.50 standard errors, so `beta_pchip_table.csv` is the curve for the sampler. h(rho) rises as rho^2 at small rho (fitted coefficient 0.124, compare sigma^2/6 = 0.156 for these fields) and falls steeply beyond rho of about 3 (-0.28 at 3.02, -4.6 at 5.00).
- Solver checks: Jacobi agrees with the default GAMG to <= 6.5e-8 where GAMG converges; rtol 1e-11 changes no Keff by more than 4.7e-8 (relative).
- Correction: the first flat-script pilot accepted diverged GAMG solves (DIVERGED_INDEFINITE_PC) at rho >= 4 (41 of 384 solves, none below). Do not use its large-rho numbers; the curve here has every solve converged.
- Not in git: keff_parts (raw per-realization results, on Juno scratch), saved fields.

## 2026-10-19 - Uncertainty figure for the external-solver curve (`runs/juno_external_2026-10/`)

- `experiments/plot_external_uncertainty.py` (2000 bootstrap resamples over the 2048 realizations): `figures/e3_external/fit_uncertainty.png` and `tables/e3_external/fit_uncertainty.csv` (median and 90% interval of h and beta per model).

## 2026-10-19 - Uncertainty figure for the external-solver curve (`runs/juno_external_2026-10/`)

- `experiments/plot_external_uncertainty.py` (2000 bootstrap resamples over the 2048 realizations): `figures/e3_external/fit_uncertainty.png` and `tables/e3_external/fit_uncertainty.csv` (median and 90% interval of h and beta per model).

## 2026-11-02 - MSM experiment: Sigma_ms rank test, primal grid FAILS at 4 local modes per block (`runs/msm_local_kle_2026-11/`)

- Command: `BRHO_ROOT=runs/msm_local_kle_2026-11 python3 experiments/run_msm_rank_test.py` (no PDE solves, seconds). Spec: `docs/msm_local_kle_experiment.md`, Section 6.
- Settings: 32 x 32, squared-exponential ell = 0.1, global KLE r = 64 (energy 0.966; lambda_63 = lambda_64 = 2.0077, lambda_65 = 1.5265, so no tie group is cut). Primal: 4 x 4 blocks of 8 x 8 cells, exactly 4 local modes per block (p = 64; the 4th and 5th local modes are not tied). Dual: 5 x 5 blocks, interfaces at (i + 1/2)/4, local dimension per block from the 95% local-energy rule (3,4,4,4,3 / 4,6,6,6,4 / 4,6,6,6,4 / 4,6,6,6,4 / 3,4,4,4,3; p = 114). tau = 1e-10.
- Result, primal: r_+ = 58 of 64 (rank of B = 58). Six singular values of B are 7e-17 to 3e-14; the next one is 0.54 (cond(B) 2e16). FAIL.
- Result, dual: r_+ = 64, singular values of B in [0.53, 1.74], cond(Sigma_ms) = 10.7. PASS.
- Where the primal deficiency sits (6-dim null space of Sigma_ms, weight per global KLE mode): 4.75 of 6 in global modes 55-58, 63, 64; about 1.2 in modes 1, 2, 3, 5, 6.
- Information only, not part of the agreed setup: with 5 local modes per block (cuts a tied pair in every block) r_+ = 63; with 6 per block (this is also what the 95% and the 90% local-energy rules give) r_+ = 64, d_min = 0.29, p = 96.
- Decision: per the spec a failure stops the study before any sampling and nothing is changed silently. No chain was run. The whitened primal sampler (experiment 3) is not available at 4 modes per block (`theta_from_c(..., whiten=True)` refuses a rank-deficient Sigma_ms).
- Code: `dual_block_index`, fixed `local_dim`, `local_field` / `local_coeffs` / `Pi` in `brho/multiscale.py` (default path bit-identical to before); `brho/msm_local.py`; `tests/test_msm_local.py`. Suite: 130 pass; the same 4 tests fail as on main before this change (2 need pytest fixtures, 2 are statistical sampler assertions).

## 2026-11-02 - MSM experiment: 3a/3b split and prior test (likelihood off) of the six samplers
- Decision (Aidan): keep 4 local modes/block; experiment 3 becomes 3a (pseudo-inverse whitening, null directions dropped) and 3b (whitening + null-space term V0 zeta, zeta in R^6 stepped with the same s). Spec updated; scripts guard primal r_+ == 58, dual r_+ == 64.
- Code: `theta_from_c(..., pinv=, zeta=)`, `range_coords`, kinds `primal_pinv` / `primal_aug` in `brho/msm_local.py`; `Vp` in `MSInnovation`; `experiments/run_msm_prior_test.py`.
- Run: 64 chains x 40,000 it., s = 0.5, burn 2,000, thin 20, `BRHO_ROOT=runs/msm_local_kle_2026-11`. Outputs in `figures|tables/msm_prior_test/`.
- Result (cov err Frob/sqrt(r); pointwise var ratio mean, min-max): global 0.023, 1.000; 3b 0.023, 1.001 (pass, equals global); 3a 0.307, 0.925, 0.80-1.01 (matches the exact P_58 prediction); raw primal (2) 0.631, 0.783, 0.31-1.22; mixture (4) 0.422, 0.619, 0.51-0.97; sequence (5) phase 1 0.631 / phase 2 0.741, 0.783 / 0.752; phase-switch field change 8%.
- Reading: alternating grids (4) does not remove the pointwise variance deficit, it deepens it (mean ratio 0.62 vs 0.78 for raw primal); it is not prior-preserving. MPSRF ~1.001 for all (range coordinates for 2, 3a, 5 phase 1).

## 2026-11-02 - MSM experiment: pilots of the six samplers (16 chains, 10,000 it., 5,000 adaptation; sequence 5,000+5,000, 2,500 adaptation per phase)
- Data: Dirichlet checkerboard (512 sensors), theta_true seed 2026, global relative noise 0.003; Phi at truth 0.57 (expected 0.5 for the global-norm likelihood).
- Acceptance after adaptation 0.23-0.28 for all; median relative error plateau ~0.020 for 1, 2, 3a, 3b and both phases of 5; mixture (4) plateaus higher, 0.035. Phase switch in 5: Phi 21.6 -> 22.0, relerr 0.0197 -> 0.0199 (the lossy projection is harmless at the plateau).
- Summaries in `runs/msm_local_kle_2026-11/pilot/<kind>/summary.json`.

## 2026-11-02 - MSM experiment: post-processing and the six sbatch scripts
- `experiments/run_msm_post.py`: AR histograms (500-it blocks after M; per grid for 4, per phase for 5), relative-error traces, MPSRF via `brho.mpsrf.mpsrf_curve` (MATLAB convention: skip 2, step 15, burn 10) on theta (range coordinates for the rank-58 runs), on local coefficients ((c, zeta) joint for 3b; both projections for 4; per phase for 5), pointwise mean/sd of log kappa and pressure from 5,000 post-M samples (2,500 per phase for 5). Tried on the pilots.
- `cluster/slurm/msm_exp{1_global,2_primal_raw,3a_primal_pinv,3b_primal_aug,4_mixture,5_sequence}.sbatch`: self-contained, flags written in the script, conda env `gd24_numba` activated explicitly and checked, tests first, then chains, then post. Not yet submitted (no cluster access from here; numba path untested here).

## 2026-11-02 - MSM experiment: selected field pairs
- `run_msm_post.py` now also writes `post/field_pairs.png`: truth and the last saved state of four chains (experiment 5: two per phase), each as (log kappa, pressure, pressure minus truth pressure) with its relative error. Example from the 3b pilot in `runs/msm_local_kle_2026-11/pilot/primal_aug/post/`.

## 2026-11-02 - MSM sbatch: no pytest in gd24_numba
- All six first jobs died at the test step (`No module named pytest` in the Juno env). The scripts now call `python tests/run_tests.py test_dirichlet test_msm_local` (the repo's pytest-free runner, which now accepts file names).

## 2026-11-03 - MSM experiment: production results and report
- Report: `runs/msm_local_kle_2026-11/report/msm_local_kle_report.{tex,pdf}` (7 pp.). Main results: 3b == global pCN (mean sd log k 0.575 vs 0.570); sd ratio to exp 1: 2 0.83, 3a 0.90, 5 0.86; relerr plateau 0.0204 for all healthy samplers; exp 5 switch Phi 23.6 -> 24.8; exp 4 fails (primal acceptance 0.16%, s at floor 1e-3, relerr 0.033, MPSRF 1.61, sd 0.22).
- Plot style: `experiments/msm_fieldplots.py` (contourf, jet; separate CMAP_STD), `run_msm_post.py --replot-only`, `run_msm_compare.py`; `post/fields.npz` now tracked. Existing field PNGs in the run folders are the old imshow style until `run_msm_post.py` is rerun on the cluster.

## 2026-11-03 - MSM: MPSRF convention and save interval
- MPSRF/PSRF now computed per the group's convention: window starts at iteration 1,000 (of the phase for exp 5 phase 2), adaptation period included, grows to the end; skip 2, step 15 saved samples; max PSRF reported; method string written into every `post_summary.json` and the spec. Previous report numbers used a window starting after M and must be recomputed (rerun `run_msm_post.py` on the cluster).
- Going forward the global theta and the local states are saved every 50 iterations (`--save-every 50` in the six sbatch scripts and the runner default); tested on 8-chain runs of 3b, 4 and 5.

## 2026-11-03 - MSM experiment plan (second round) implemented
- Plan: `docs/msm_experiment_plan_2026-11-03.md` (13 runs + post-only rerun of the first-pass 4 and 5; reruns 1, 2, 3a, 3b with 50-iteration saving and 10,000 field samples; alternating 6a-6d with the field-norm least-squares lift and frozen offset; 5b exact switch; 2-6, 2-8; 4-8; 4b).
- Code: `field_lift` in `brho/msm_local.py`; kinds `alt`, `mixture_inn`, `sequence_exact` in `brho/msm_sampler.py`; `--primal-dim`, `--alt-L`, `--alt-no-offset` in `run_msm_chains.py`; post script handles all kinds and primal dim 6/8; tests `tests/test_msm_sampler.py`; prior test `run_msm_prior_test2.py` (alt variants sit at the predicted (Sigma_p + Sigma_d)/2, variance ratio 0.77; exp 4 reproduces 0.62).
- 14 new sbatch scripts; the six first-pass scripts are marked FIRST PASS (save-every restored to 100). Tiny runs: 5b Phi before = after the switch exactly; 4-8 primal acceptance 0.22.

## 2026-11-04 - MSM round-2 report
- Collected all 15 production runs (post_summary.json, fields.npz) into tables/msm_round2 and runs/msm_local_kle_2026-11/compare2 via experiments/make_msm_round2_table.py and make_msm_round2_figures.py.
- Report: runs/msm_local_kle_2026-11/report/msm_round2_report.{tex,pdf} (6 pp). Main result: only 3b matches the global posterior sd (ratio 1.01); all faster samplers are 10-17% too narrow (mixtures 4/4.8 collapse, ratios 0.38/0.44; their "convergence" at 23k/16k is a false crossing). 114-dim dual-projection MPSRFs are not interpretable (rank 64).
- Earlier failure of msm-post-old: summary.json was absent from the cluster checkout (diverged branch); run_msm_post.py now also caps the field sample at the available population.

## 2026-11-04 grid-refinement study of global pCN (branch gridarms)
New `brho/gridstudy.py`, runners `experiments/run_grid_{chains,post,compare}.py`, `grid_fisher_check.py`, nine sbatch jobs
(`cluster/gen_grid_sbatch.py`, `submit_grid_arms.sh`), tests, and `docs/grid_arms_experiment.md` (incl. why sigma_abs = 0.0167).
Pilot: arm-3 step 0.033 (16) -> 0.0084 (64), acceptance ~0.28, ~8 min per 100k-iteration chain at 64x64 in the sandbox.

## 2026-11-05 paper-MSM study built (brho/msmpaper.py, 8 experiments + prior test); pilots OK, cluster runs pending.
## 2026-11-05 grid-refinement study: results report
`runs/grid_arms_2026-11/report/grid_arms_report.{tex,pdf}` (generated by `experiments/make_grid_report.py` from `compare/table.json` and `*/post/`).
Arms 1/2 grid-independent (step 0.0513, 21-22k it. to MPSRF<1.2); arm 3 concentrates (sd 0.547/0.445/0.324), step halves per refinement, MPSRF<1.2 at 21k/79k/none (64x64 MPSRF 1.457 at 100k).

## 2026-11-10 domain-decomposed MCMC (spline interface) competitor, experiment 7 (branch dd-mcmc-study)
New `brho/msm_dd.py`, `experiments/run_dd_chains.py`, `run_dd_post.py`, `tests/test_msm_dd.py`, sbatch `msm_exp7_dd_{primal,dual}`, spec `docs/dd_mcmc_experiment.md`. 2D thin-plate spline replaces the paper's 1D GP (interface error ~0.4%). ~4 s per 50k-iteration chain. Smoke runs: assembled fields have global relerr ~0.17 even with exact interface pressures (frozen-Dirichlet property); production runs pending.

## 2026-11-10 flux studies (experiment 8): interface flux data for global and DD samplers
New `brho/msm_flux.py` (224 flux data on every other face of the 14 primal+dual interface lines, noise 0.3%, own random stream so pressure data unchanged; global-norm likelihood term; `FluxGlobalData`, per-block one-sided flux `BlockFlux`), `--flux-noise-rel/--flux-sigma-rel` in `run_msm_chains.py` (global) and `run_dd_chains.py`, assembled-field flux misfit in `run_dd_post.py`, sbatch `msm_exp8_{global_flux,ddflux_primal,ddflux_dual}`, spec `docs/dd_flux_experiment.md`, 3 new tests.
Likelihood level for flux is 0.08, not 0.003: the spline interface pressure makes the one-sided block flux 7.1% (primal) / 7.7% (dual) off the true flux.
Sandbox pilot (16 chains x 20k it., NB sandbox truth for seed 2026 differs from the cluster's): rms error of posterior mean / sd of log k: global 0.457/0.561, global+flux 0.253/0.383, DD primal 0.703/0.763 -> +flux 0.479/0.535, DD dual 0.733/0.769 -> +flux 0.497/0.515; sensor misfit of assembled samples 0.166 -> 0.094 (primal), 0.158 -> 0.081 (dual) vs 0.0195 global. Sup MPSRF over subdomains is below 1.2 at the first curve point (1,750 it.) with and without flux; the "ignore first 10 curve points" rule hides this.

## 2026-11-10 two-stage protocol for the DD and flux studies
`--step-from <pilot>`, `--init-scale`, `--burn` in `run_dd_chains.py` / `run_msm_chains.py` (global); post scripts discard `burn` when set; `--mpsrf-step-its 100`. All exp7/exp8 sbatch scripts regenerated: pilot 10k with adaptation, then restart (50k per subdomain, 100k global) from fresh prior draws with frozen step (geometric mean of the pilot step sizes over the last 30%), burn 1k. New `msm_exp7_global_ref.sbatch` (no-flux global, same protocol). Smoke test: frozen-step restarts accept 24-33% (DD blocks), 26% (global).

## 2026-11-11 plain Gibbs for the Robin flux datum (exp. 13) and noise-level flux global reference (exp. 14)
`brho/msm_dd_gibbs.py` (GibbsBlock, exact Gaussian draw of h given c), `--h-prior-rel/--h-corr-len` in `run_dd_chains.py`, test in `tests/test_msm_dd.py`, spec `docs/dd_gibbs_experiment.md`, sbatch `msm_exp13_dd_gibbs{03,10}_{primal,dual}`, `msm_exp14_global_sharp_fluxnoise_10M`. Correction: flux weight 0.08 is a global-norm level, i.e. ~1.2 x rms flux per datum, so exp. 9/11/12 global+flux barely uses the flux data. Exp. 12 (10M, 64 chains) converged: first below MPSRF 1.2 at 2.28M (flux) / 3.39M (no flux), final 1.04 / 1.08, acceptance 25.5%.

## 2026-11-12 interior flux, per-face h prior, same-basis global
- Data parity: DD chains used only their own boundary-line flux; added interior-line flux likelihood and per-face h prior (sandbox: no gain at default bases, error 0.047->0.032 at bases 10/0.99 but MPSRF 4-18 at 20k its).
- New kind `dual_raw`; exp15/exp16 sbatch: global likelihood + flux at noise level in the primal (96) / dual (114) local-KLE coefficients, 2M iterations.

## 2026-11-12 Neumann + pressure variant (sandbox: no gain) and overlapping subdomains with moved flux lines (exp. 17)
- `brho/msm_dd_neumann.py` (NeumannBlock: flux h as boundary condition, interface pressure as data, constant integrated out for blocks without a Dirichlet side). Sandbox sweep, bases 10/0.99: err 0.026-0.032 (Robin-Gibbs 0.032-0.034), unconverged; 6/0.95: no gain (0.081-0.094 vs 0.085-0.106). Branch `neumann-pressure`.
- Linearised sd with realistic noise: block own sensors + flux 0.028 / 0.040 (primal / dual); + boundary pressure at its actual error 0.021 / 0.030 (idealised exact pressure 0.005 / 0.007). Local-basis truncation residual 0.043 / 0.038 at 10/0.99, 0.13 / 0.14 at 6/0.95. Doubling the local modes gives 0.001-0.02.
- Linearised halo information (extended-region sensors + flux): sd of core cells 0.028 -> 0.017 (halo 1) -> 0.014 (halo 2) -> 0.008 (halo 4), primal.
- Overlap: `--overlap-energy`, `--overlap-halo-sensors`, `--flux-lines boundaries`; halo 2 with the Dirichlet spline interface does not mix under the sharp likelihood (sandbox); exp. 17 sbatch generated by `cluster/gen_overlap_sbatch.py`.

## 2026-11-12 exp. 17 results (cluster, branch results-exp17): overlapping subdomains + Robin-Gibbs
Error / sd of the posterior mean of log k, 64 chains, 100k iterations, all sensors of the extended block:
halo 2 dual 99% 0.0206 / 0.064 (sup-MPSRF 1.89), halo 2 primal 99% 0.0249 / 0.074 (2.10), halo 4 primal 99% 0.0308 / 0.121 (2.10), halo 4 dual 99% 0.0330 / 0.117 (2.59);
95% energy: 0.097-0.17 (truncation-limited, converged: MPSRF 1.04-1.09).  References: non-overlapping Robin-Gibbs 0.081-0.105, same-basis global 0.0105, 64-mode global 0.0045.
The 99% runs are NOT converged (MPSRF about 2); to be extended.  Halo 2 used 192 (primal) / 256 (dual) flux faces on the moved lines, halo 4 the standard 224.

## 2026-11-13 Blended assembly (no gain) and the limits of DD-MCMC; neighbour-conditioning checks
- Blended (partition-of-unity) vs core assembly, sandbox, halo 2, Robin-Gibbs: primal 95% 0.0915 vs 0.0924; dual 95% 0.1327 vs 0.1336; primal 99% 0.0529 vs 0.0493 (30k iterations, MPSRF 1.4-6, unconverged). Assembly is not what limits the error.
- Neighbour-conditioned (DDKLE) sampler checks: frozen directions given neighbours, Gaussianity of stage-1 posteriors, prior-data conflict. Not built. Summary and reasoning: `docs/dd_limits_and_open_ideas.md`; script `experiments/dd_frozen_directions_check.py`.

## 2026-11-13 Exp. 18 prepared: noise scaling of the non-overlapping DD
Tests whether the DD with f = 1, 3, 6.5 x more precise data approaches the global sampler (exp. 14). New flags `--s-min`, `--adapt-every` in `run_dd_chains.py` (defaults unchanged, tests pass), generator `cluster/gen_noise_sbatch.py`, six sbatch scripts, `cluster/submit_noise_scaling.sh`, spec `docs/dd_noise_scaling_experiment.md`. Not yet run on the cluster.

## 2026-11-17 Stage 9: replication of the original paper's setup (Xu, Liao & Li 2022), strip forward model and first global test
- Source: arXiv 2211.04026, numerical study. -div(a grad u) = f on (0,3) x (0,1), f = 3 exp(-|x - (1.5, 0.5)|^2), u = 0 left and right, no flow top and bottom; exponential covariance exp(-|x1-y1|/L - |x2-y2|/L), mean 1, sd 0.25, L = 2, 1, 0.5; global KLE d = 27, 87, 307 and local (1 x 1 strip) 11, 3 (read from the extraction; our own count gives 31), 109 at 95%; uniform [-1, 1] coefficients; 161 sensors at x1 = 0.125 i (i = 1..23), x2 = 0.125 j (j = 1..7); noise sd 1% of the mean observation; 3 strips, 2 interfaces, GP-fitted interface (4-5 training points, interface error ~1e-3); random-walk MH, DD 1e4/2e4/4e4 samples against global 1e3/2e3/4e3 at roughly equal cost. Paper result (Table 4, relative L2 error of the posterior mean of a): DD 5.2e-2 / 7.9e-2 / 1.08e-1, global 1.34e-1 / 2.14e-1 / 1.81e-1 for L = 2 / 1 / 0.5. No variance error, ESS or runtime reported.
- Decisions (user, 2026-11-17): use our Gaussian priors (log a sd 0.25; the paper's uniform coefficients have effective sd about 0.14, so ours is about 1.7 x wider, to be stated in the write-up); match the paper's mode counts (global 27/87/307, local 11/31/109) instead of an energy level; our Dirichlet spline interface instead of their GP; 3 strips (1 x 3) and 6 strips (3 x 2); L = 2, 1, 0.5; report iterations to convergence (MPSRF) and take variance and error from post-convergence samples; equal-iterations comparison next to their equal-cost one. Added to the to-do list as Stage 9.
- Mode counts and energy on our 96 x 32 cell-centre grid: global 27 / 87 / 307 keep 95.1% / 95.4% / 96.7% of the variance (95% would give 27 / 82 / 233). L = 2 matches the paper at exactly 95%; at L = 0.5 their count is about 30% above ours (their finite-element or mass-weighting convention, or a higher level; not resolved). Local counts at 95% on 33 x 33: 12 / 31 / 85.
- Code: `brho/strip.py` (StripForward cell-centred FV, harmonic transmissibilities, half-cell Dirichlet ends, midpoint source; sensor operator = average of the 4 cells around each corner; discrete tensor KLE; StripProblem with truth seed 2026; `run_pcn`), `experiments/strip_global_test.py`. Checks: outflow equals the integral of f to 1e-14; sensor values change by 2e-4 between m = 32 and 64 cells per unit (second order); 3.8-4.2 ms per solve at 96 x 32. Noise sd 0.0145-0.0159 absolute.
- First global test (L = 2, r = 27, 8 chains, 40k iterations, adaptation 8k, `runs/strip_test/L2_40k.{json,log}`): acceptance 0.28, step 0.0138, MPSRF 22 at 200 iterations, 6.8 at 20k, 4.9 at 40k (not converged); mean error of a 3.1% and posterior sd of log a about 0.05 against a prior sd 0.24 (unconverged, not to be quoted). The 1% noise on 161 sensors makes this much tighter than the earlier problems (sd 0.25-0.5), so likelihood-only pCN needs about 1e5-1e6 iterations; 40k took 10 minutes on 2 cores. The paper's global chains (1e3-4e3 samples) cannot have converged either.
- Next: global jobs for L = 2, 1, 0.5 (64 chains, tune-then-restart) sized from a longer pilot; DD runner for the 1 x 3 and 3 x 2 layouts.

## 2026-11-17 Stage 9 extension: sampling efficiency against stochastic dimension (decided, not built)
- Question: does the gain from the multi-scale KLE basis grow with stochastic dimension? The existing dd_end runs say no (`experiments/dd_end_msm_speedup.py`, `msm_speedup_vs_dimension.png`): global/MSM iterations to MPSRF < 1.2 grow with block count at fixed ell (pressure only, ell 0.1: 0.74 / 1.31 / 2.2 for 2x2 / 4x4 / 8x8) but at fixed block count shrink as ell falls (4x4 pressure: 1.8 / 1.3 / 1.2 for r = 19 / 64 / 208); the cells also differ in truncation, so this is confounded.
- Design (user, 2026-11-17), part of Stage 9, equal truncation: tile 1, 2, 4, 8 ... identical blocks along the strip with ell, block size, data per block, noise and truncation fixed, so the dimension and the information both scale with the block count. Samplers on the same likelihood: global-basis pCN, plain MSM-basis pCN, blocked delayed-acceptance pCN in the MSM basis (local frozen-interface likelihood as stage 1, global likelihood as stage 2, exact target; coarse block-level modes by global pCN because Dirichlet-local problems are blind to block level), and the DD sampler as the biased reference. Metrics: iterations to MPSRF < 1.2, ESS per iteration and per second, stage-1 and stage-2 acceptance. Prediction: iterations per sweep flat in dimension for the blocked sampler, growing for the two global ones.
- Not built; the global Stage 9 runs are not started either (user, 2026-11-17).

## 2026-11-17 Plan sequencing for Stage 9
Finish stages 1 to 8, write the first paper, then run Stage 9 (paper replication and the efficiency-against-dimension extension) and write the second paper. Nothing in Stage 9 is generated or submitted before then.

## 2026-11-18 Stages 6, 7, 8 collected (107 of 107 rows; only the excluded l-64-DD+ above sup-MPSRF 1.2)
- Stage 6 (three truths, ell 0.1, 4 x 4; `three_truth.csv`): DD error ratio 1.66 (range 0.20) pressure only, 1.68 (0.40) with flux; sd ratio 1.39 (0.02) and 1.48 (0.07); pooled sd ratio 1.5 / 1.9; MSM basis error ratio 1.08 / 1.02, sd ratio 0.83 pressure only (overconfident on all three truths).
- Stage 7 (noise sweep, ell 0.1, 4 x 4, truth 2026; `noise_sweep.csv`, `noise_sweep.png`; eps x 0.5 / 1 / 2): global references converge at every level (sup-MPSRF 1.00-1.02; eps x 0.5 needed 6M iterations pressure only, 2M with flux). DD primal error ratio pressure only 1.80 / 1.74 / 1.50, with flux 2.26 / 1.87 / 1.58; sd ratio pressure only 1.47 / 1.39 / 1.31, with flux 1.72 / 1.50 / 1.35. The gap grows as the noise falls and shrinks as it grows, as predicted, but is still 1.5 to 1.6 at eps x 2. Pressure-only error steps are within the truth spread (0.2); the flux error range 2.26 to 1.58 and the sd ratios of both data types exceed it.
- Stage 8 (overlap, ell 0.1, 4 x 4, flux, halo 4 reaching the dual lines, same data as the global run, `j-16-DD-H_t2026`): sup-MPSRF 1.00, error ratio 1.35, sd ratio 1.16, 90% coverage 0.86, against the non-overlapping primal 1.87, 1.50 (three-truth mean 1.68 with range 0.40, minimum 1.47). One truth only, so read as a strong indication that overlap moves DD toward global, not a measured size.

## 2026-11-18 H1-H5 verdicts (written into the paper draft, section 5 Results)
- H1 partly supported: the gap shrinks as eps grows (flux error ratio 2.26 / 1.87 / 1.58 at eps x 0.5 / 1 / 2) but is 1.5 to 1.6 at eps x 2; larger with flux for the sd ratio (1.48 against 1.39, beyond the spread) but not for the error ratio (1.68 against 1.66, within the spread; flux is lower at ell 0.2).
- H2 not supported as stated: pressure only falls with block side over ell, flux does not; along the fixed ratio 2.5 the flux gap rises with block count (1.30 / 1.87 / 3.06), pressure only falls (2.53 / 1.74 / 1.46).
- H3 supported except pressure only at ell 0.2, where the MSM basis already costs 1.6 to 2.1.
- H4 supported for accuracy (error ratio rises with block count in all six families), not for the side-over-ell mechanism.
- H5: overlap supported and larger than predicted (error ratio 1.35, sd 1.16 against 1.68 and 1.48; about 60% of the gap, one truth); dual and pooled refuted (no better than primal; pooled sd wider).
- Overlap cost (j-16-DD-H against j-16-DD, same 300k iterations): 64 s against 46 s per chain (1.4 x per block iteration); first MPSRF below 1.2 at 3711 against 375 iterations (10 x); about 14 x more work to converge than the non-overlapping DD, about 0.55 of the global pCN time (12.7 s against 22.9 s, upper bound with all blocks run to the common convergence iteration).

## 2026-11-18 Stage 8 extension: overlap at ell 0.05, 4 x 4, flux (generated, not submitted)
- Why: the ell 0.1 overlap cut the DD error gap by about 60% (error ratio 1.35 against 1.87). At ell 0.05 the non-overlapping 4 x 4 flux run has the same ratio (1.88, sd 1.49), and a halo reaching the dual lines is 8 cells = 2.5 ell (against 4 cells = 1.25 ell at ell 0.1), so the theory (error falling like exp(-c w^2 / ell^2) in the halo width) predicts a larger gain.
- Design: two runs, halo 8 (`l-16-DD-H`) and halo 4 (`l-16-DD-H4`, same width in ell as at ell 0.1), truth 2026, 64 chains, pilot 50k, restart 300k, burn 60k (auto-burn extends), 6 h limit each, global reference f_t2026 (sup-MPSRF 1.04). Generated with `python3 cluster/gen_dd_end_sbatch.py --stage 8 --ell 0.05` (new `--ell` filter, `halo` key in the cell definition, `DDH_OVERRIDE` for the restart and hours); submit with `bash cluster/submit_dd_end_s8_t2026.sh`.
- Timing on the dev machine (200 iterations, 2 chains, banded solvers): 0.5 ms per block iteration without halo, 2.0 ms with halo 8 (4 x slower; 1.4 x at ell 0.1). Estimate for halo 8: restart about 2.7 h plus pilot 0.5 h; expected iterations to converge about 10 x the non-overlapping 9.4k.
- The collected sheet is now 109 rows (107 done).

## 2026-11-18 Stage 8 extension collected: overlap at ell 0.05, 4 x 4, flux, truth 2026 (109 of 109 rows; above sup-MPSRF 1.2: l-16-DD-H4 and the excluded l-64-DD+)
| run | error ratio | sd ratio | 90% coverage | sup-MPSRF | iterations to MPSRF < 1.2 |
|---|---|---|---|---|---|
| l-16-DD (no overlap, 150k its) | 1.88 | 1.49 | 0.86 | 1.01 | 9.4k |
| l-16-DD-H (halo 8 = 2.5 ell, 300k its) | 1.23 | 1.10 | 0.87 | 1.04 | 66.7k (stays below from 68.8k) |
| l-16-DD-H4 (halo 4 = 1.25 ell, 300k its) | 2.08 | 0.97 | 0.57 | 6.96 | never |
- Halo 8 works: it closes about 65% of the error gap (1.88 -> 1.23), more than at ell 0.1 (1.87 -> 1.35, about 60%; sd 1.50 -> 1.16), as the exp(-c w^2 / ell^2) heuristic predicts for a halo that is 2.5 ell wide against 1.25 ell. One truth, so a strong indication rather than a measured size.
- Cost of halo 8 in iterations: 66.7k against 9.4k to cross 1.2 (7.1 x), the same order as at ell 0.1 (10 x). sec_per_chain 277 s against 274 s is NOT comparable (300k against 150k iterations; the dev-machine timing predicted 4 x per block iteration); I have not resolved why the per-iteration time is not higher, so no wall-time ratio is claimed. Global f_t2026 crosses 1.2 at 351k iterations.
- Halo 4 is UNCONVERGED and not used for any conclusion. All 300k iterations ran (acceptance 0.25 in every block). 15 of 16 blocks converged (MPSRF 1.01 to 1.03); block 1 did not (MPSRF 6.96, max-PSRF 1.37). Assembled flux misfit 0.29 against noise 0.09 (halo 8: 0.14), so a poor fit as well as a disagreement between chains in block 1. Not yet separated: multimodality in block 1 versus a poor fit. Open: run experiments/dd_end_block_diag.py on block 1, or rerun with a longer chain. Until then the halo-width claim rests on halo 8 against no overlap, and the halo-4 run is reported as unconverged.

## 2026-11-18 Correction: the ell 0.05 halo-4 run was not a flux-Robin run (design flaw, found by the user's question)
- At ell 0.05 (n = 64, 4 x 4) the flux data sit on the primal lines (16, 32, 48) and dual lines (8, 24, 40, 56). A halo of 8 puts the extended boundaries on those lines (Robin + Gibbs applies on all 48 interface sides). A halo of 4 puts them at 12, 20, 28, ... which carry no flux data, and DDGrid.set_robin leaves sides off the flux lines as Dirichlet. Verified by building both grids: Robin sides 48 of 48 for halo 8, 0 of 48 for halo 4.
- So halo 4 ran with the Dirichlet spline interface on the extended boundary, no interface flux and no Gibbs h: the sharp-likelihood hard-Dirichlet case of Exp. 17 (docs/dd_overlap_robin_experiment.md, halo 2: "extended boundary off every flux line"), which failed there as well. The flux data are the same data (same seed, same 448 faces) but never enter this run. This explains the flux misfit 0.29 against noise 0.09 and the unconverged block 1. At ell 0.1 the 4-cell halo reaches the dual lines, so that run was fine.
- Consequence: the halo-4 run says nothing about halo width in ell. It is a different method (Dirichlet) and is withdrawn from the halo comparison. The halo-width question needs `--flux-lines boundaries` (flux lines moved to the extended boundaries, already implemented for Exp. 17), which also changes the data (the faces measured) unless the same faces are kept; to be decided.

## 2026-11-18 Decision: the halo-4 run at ell 0.05 is not rerun
- Moving the flux data to the extended boundaries changes the data, so it would need a new global reference; the user judged the story complete without it. The ell 0.05 halo-4 run stays withdrawn (Dirichlet, no flux), and the halo-width-in-ell against halo-as-fraction-of-block question is not tested.
- For the conclusion section: overlap with Robin flux is a promising method when interface flux data exist (error gap cut by about 60% at ell 0.1 and about 65% at ell 0.05, one truth each, with about 7 to 10 times more iterations to converge). Open: whether it improves in higher stochastic dimension and at smaller correlation length (Stage 9 dimension series and further ell values).

## 2026-12-04 Planned: overlap without flux coupling (pressure-only, ell 0.1, 4 x 4, Dirichlet spline interface)
- Question: did we ever test overlapping subdomains without the flux-data coupling? Not at study scale. Stage 8 overlap runs (j-16-DD-H, l-16-DD-H) use Robin + Gibbs flux. Without flux only sandbox pilots exist (docs/dd_overlap_robin_experiment.md: halo 2 error 0.64 / sd 0.70, halo 4 0.46 / 0.52 under the study likelihood, no clear gain; under the sharp per-sensor likelihood the halo-4 variants were unconverged, sup-MPSRF 8-10) and exp. 17 note "halo 2 with the Dirichlet spline interface does not mix under the sharp likelihood". The withdrawn l-16-DD-H4 (ell 0.05) ran Dirichlet with no interface flux but is unconverged and not a clean test.
- Planned run (not submitted): primal 4 x 4, halo 4 cells, local energy 95%, Dirichlet thin-plate-spline interface, no flux, truth 2026, 64 chains, pilot-tuned restart; same noise as the pressure-only references (epsilon 0.0364, data_relerr 0.0364, sigma_rel 0.0016087, data seed 2026), so it is compared directly with the pressure-only global reference. Reference points: pressure-only DD i-16-DD error ratio 1.74, sd ratio 1.39; flux overlap 1.35 / 1.16 against 1.87 / 1.50 non-overlapping.
- Aim: compare how much worse the pressure-only overlap field fit is relative to global with how much worse the flux version is. Added to the experiment to-do list (after Stage 8, before Stage 9).
## 2026-12-03 - Example-2 MSM study: design, code, pre-run checks (branch `ex2-msm-study`)
- Design (agreed with Aidan): JCP 2024 Example 2 (32 x 32, L_x = 0.2, L_y = 0.06, 64 global modes) without the two-stage filter; relative-error likelihood with eps = 0.001 and matching noise; truth seed 2029 from the global KLE; projected MSM (theta = B c, not whitened). Six arms: ga (all at once, 25%), g1 (one theta, 50%), m2_1 / m4_1 (one local coefficient, 50%), m2_s / m4_s (one subdomain, 50%); one beta per arm, warm-up then restart with beta frozen; 64 chains, 200k iterations first, extendable. Doc: `docs/ex2_msm_experiment.md`.
- New: `Permeameter(solver="banded")` (banded Cholesky): 0.31 ms against 1.26 ms (splu) at 32 x 32, same pressures to 1e-14; default unchanged.
- Pre-run checks (`runs/ex2_msm_2026-12/prerun/`): Nystrom KLE energy 97.80% at r = 64 (NQ = 48; NQ = 16 is under-resolved for L_y = 0.06). Rank of B B^T: 57 (2x2), 51 (4x4); 35% (2x2) and 45% (4x4) of the truth's norm lies outside the range of B. Prior test passes for all arms.
- Pilot (4 chains, 20k + 40k, local): warm-up hits every target; checkpoint extension, post and compare work. Next: `bash cluster/submit_ex2.sh` on Juno.
- Decision (same day): burn-in 10,000 iterations for the relative-error posterior, posterior fields and samples; MPSRF stays computed from iteration 0 (group convention). Banded solver confirmed for this study.
- Added arms m2_a and m4_a (MSM, all 64 local coefficients at once, 25% target) so every MSM scan has an all-at-once partner on the same target. Pilot (4 chains, 40k; not converged, indicative only): MPSRF on the range coordinates at 40k is ga 18.2 vs m2_a 11.4 and m4_a 8.5, i.e. the MSM target is easier even with the same all-at-once update.

## 2026-12-03 - Example-2 MSM study: 200k results (64 chains per arm; results in PR #293)
- No arm reaches MPSRF < 1.2 by 200k. MPSRF at 200k (range coordinates for MSM): ga 1.34, g1 5.69; m2_a 1.27, m2_s 1.37, m2_1 5.24; m4_a 1.20, m4_s 1.33, m4_1 2.72. Same ordering in every parameterization: all at once <~ one subdomain << one coefficient.
- AR on target in every arm (25.6-25.7% / 50.3-51.1%); with one shared beta, one-at-a-time per-coordinate AR spreads 6-92% (g1), 7-86% (m2_1), 12-80% (m4_1).
- Posterior: log-kappa sd (mean pointwise) ga 0.61, 2x2 MSM 0.54, 4x4 MSM 0.46-0.49 (narrower projected prior); tail relative error median ga 0.0067, MSM 0.0072. The ~0.007 misfit is what the relative-error likelihood implies (variance eps^2 ||d||^2 for the whole residual, ~sqrt(512) wider per datum than the added noise), not a fitting failure.
- Next: `cluster/submit_ex2_extend.sh` (branch `ex2-extend`) to extend all arms, e.g. to 1M.


## 2026-12-04 To do: IACT / ESS analysis of the DD comparisons
- Why: iterations to MPSRF < 1.2 measure the transient; the integrated autocorrelation time (IACT) measures mixing after it and gives cost per effective sample (ESS per CPU-second). Most relevant for the overlap runs (about 10 x more iterations to cross 1.2): it separates a long transient from permanently slower mixing.
- Method: the user's MATLAB script (benchmark-paper approach): per-chain autocovariance matrices of the local coefficients after burn-in, averaged over the 64 chains; trace against lag with a 1% threshold line and an exponential fit; tau = largest generalised eigenvalue of (windowed integrated autocovariance, C_0), the worst linear functional, in iterations (lag x thinning).
- DD: tau per block. For a sum of block functionals the assembled IACT is a variance-weighted average of the block IACTs, hence at most the largest; for independent reversible block chains the worst case over assembled linear functionals equals the largest block value. Compute per block (the estimated cross-covariances between independently paired chains are noise). Needs the blocks to be independent (each block draws its own interface flux h; to be confirmed in the code) and reports a bound over the measured functionals, not over all.
- Script checks before use: thinning and burn-in from each summary.json (not 50 and 21); the extra division by the number of chains in the integrated sum (m_auto is already a chain mean) would make tau 64 x too small; memory of the 4D autocovariance for the global runs; lag axis offset by one thinning step; error when the 1% line is never crossed.
- Not run. Added to the experiment to-do list after the pressure-only overlap item. Applies first to i-16-DD-H and the 4 x 4 ell 0.1 runs.

## 2026-12-04 IACT / ESS estimator written (not yet run on the cluster chains)
- `experiments/iact_ess.py` (test: `tests/test_iact.py`, 3 pass): per chain autocovariance lags 0..K by FFT (one chain at a time, lags truncated, so memory O(n L + n^2 K) with no factor M) or direct products when K is small; mean over chains; tau = largest generalised eigenvalue of (windowed integrated autocovariance, C(0)) in iterations; Sokal window s >= 5 tau / D on a geometric grid; ESS = M N D / tau. `--blocks` gives one tau per DD block (arrays c_00, c_01, ...), `--key` a global / MSM run (theta or c). Thinning D = settings.save_every and the burn-in are read from summary.json, `--extra-thin q` thins further. Writes RUN/post/iact.json (per-block tau, largest tau, smallest ESS, ESS per CPU-second from sec_per_chain).
- Check of the MATLAB script (Python re-implementation on AR(1) chains with known tau, M = 64, N = 4000, D = 50): the extra factor 1/dims(3) on line 98 makes tau exactly 64 times too small (14.5 against 929 for a true 950 iterations); m_auto is already the chain mean. FFT and direct autocovariances agree to 6e-16.
- The largest eigenvalue over n directions is biased upwards when n is large against M N / tau (AR(1), tau 304 it.: n = 2: 298, n = 8: 328, n = 64: 454 to 464 with M = 64). The script also reports a held-out tau (slowest direction found on half of the chains, tau measured on the other half and the reverse): 297, 289, 284, a lower bound of the worst-direction tau. Use both for the global runs (n = 64, 208); per-block DD values (small n) are not affected.
- Flags in the output: window_reached, resolved (tau > 2 D, otherwise the saved spacing floors the estimate and tau is an upper bound; likely for fast DD blocks with D = 16 to 50), long_enough (N D / tau >= 50, otherwise a lower bound). Timing: n = 64, M = 64, N = 4000, K = 500: 31 s.

## 2026-12-04 Pressure-only overlap i-16-DD-H: job generated (not yet run)
- Context: `bash cluster/submit_dd_end_s8_t2026.sh` was run by mistake; it submits the two ell 0.05 flux overlap jobs (l-16-DD-H, halo 8, and the withdrawn l-16-DD-H4), not the pressure-only run, which did not exist yet. Those jobs write to the original output folders with the same seeds; their results are not to be pushed (committed results stand; a finished rerun is only a reproducibility check against error ratio 1.23, sd ratio 1.10, sup-MPSRF 1.04, 66.7k iterations).
- New cell `i-16-DD-H` (ell 0.1, 4 x 4, pressure only, halo 4 cells, Dirichlet thin-plate-spline interface, no flux) in `experiments/dd_end_cells.py`; generator option `--label` in `cluster/gen_dd_end_sbatch.py` (stage 8 itself now selects only the flux overlap cells, so its submit script cannot start the pressure-only run). Generated: `cluster/slurm/dd_end_s8_t2026_i-16-DD-H.sbatch` and `cluster/submit_dd_end_s8_i-16-DD-H_t2026.sh`; manifest row planned.
- Settings equal the pressure-only reference i-16-DD: sigma_rel 0.0016086679, data_relerr 0.0364, data seed 2026, 64 chains, save every 40, pilot 50k adapt, restart 800k with the pilot step, restart seed 1007, burn 240000 (30%, set for this cell only to match i-16-DD); post compares with the pressure-only global run c_t2026 (--ref). Output `runs/msm_local_kle_2026-11/dd_end/l0.1/p/i-16-DD-H_t2026`. Time limit 2 h (i-16-DD took 764 s wall; expect about 1.4 x per block iteration).
- Submit: `bash cluster/submit_dd_end_s8_i-16-DD-H_t2026.sh`. Compare with c (global, pressure only), i-16-DD (non-overlapping 1.74 / 1.39 against global) and the flux overlap (1.87 to 1.35 and 1.50 to 1.16).
## 2026-12-04 - Example-2 MSM study: extend the one-at-a-time arms
- 1M results (64 chains): MPSRF stays below 1.2 from ga 319k, m2_a 254k, m4_a 202k, m2_s 424k, m4_s 301k solves; g1 (2.07), m2_1 (2.39), m4_1 (1.42) not converged at 1M.
- `cluster/submit_ex2_extend.sh` takes an optional arm list and scales the time limit (60 min + 20 min per million) and the posterior-field stride (500 per million) with N_ITER. Planned: `bash cluster/submit_ex2_extend.sh 5000000 g1 m2_1 m4_1`.

## 2026-12-04 - Example-2 MSM study: final results (5M one-at-a-time arms; PR #298)
- Forward solves per chain until MPSRF stays below 1.2 (64 chains): global ga 319k, g1 4.36M; MSM 2x2 m2_a 254k, m2_s 424k, m2_1 not by 5M (1.30); MSM 4x4 m4_a 202k, m4_s 301k, m4_1 2.37M. Ranking in every parameterization: all at once < one subdomain << one coefficient (12-20+ times the solves).
- MSM vs global with the same update: all-at-once 1.3x (2x2) and 1.6x (4x4) fewer solves; one-at-a-time 4x4 1.8x fewer, 2x2 slower than global. MSM posteriors are narrower (log-kappa sd 11% / 23% below the global reference, low-variance bands at subdomain interfaces) and fit slightly worse (relative error 0.0071-0.0072 vs 0.0067).
- The converged g1 confirms the ga reference (sd 0.62 vs 0.61, same misfit distribution and posterior mean); the three arms within each MSM partition agree with each other.
- Paper comparison: one-at-a-time ordering (global worst, 4x4 best) reproduced at 170k; not directly comparable (their 4-chain MPSRF tests at most 3 directions, wider likelihood, two-stage, interface averaging). Write-up: `docs/ex2_msm_experiment.md`, section "Results".

## 2026-12-04 Pressure-only overlap i-16-DD-H collected (ell 0.1, 4 x 4, truth 2026; 110 of 110 rows; above sup-MPSRF 1.2: l-16-DD-H4, l-64-DD+)
| cell | err | sd | err/sd | cover90 | sup-MPSRF | its to MPSRF<1.2 | err ratio | sd ratio |
|---|---|---|---|---|---|---|---|---|
| c global, pressure only | 0.412 | 0.520 | 0.79 | 0.99 | 1.02 | 139,867 | 1 | 1 |
| i-16-DD (no overlap) | 0.716 | 0.722 | 0.99 | 0.91 | 1.00 | 227 | 1.74 | 1.39 |
| i-16-DD-H (overlap, halo 4, Dirichlet) | 0.636 | 0.634 | 1.00 | 0.90 | 1.00 | 4,485 | 1.54 | 1.22 |
| d global, pressure + flux | 0.225 | 0.246 | 0.91 | 0.93 | 1.01 | 21,993 | 1 | 1 |
| j-16-DD (no overlap, Robin + Gibbs) | 0.422 | 0.370 | 1.14 | 0.84 | 1.00 | 375 | 1.87 | 1.50 |
| j-16-DD-H (overlap, Robin + Gibbs) | 0.305 | 0.286 | 1.07 | 0.86 | 1.00 | 3,711 | 1.35 | 1.16 |
- The pressure-only overlap converged (all 64 chains, sup-MPSRF 1.001, stays below 1.2 from 4,640). Overlap closes 26% of the pressure-only error gap to global (1.74 to 1.54) and 44% of the sd gap (1.39 to 1.22); with flux it closes 60% and 68% (1.87 to 1.35, 1.50 to 1.16). One truth, one run each.
- Cost: iterations to MPSRF < 1.2 rise 19.8 x without flux (227 to 4,485) and 9.9 x with flux (375 to 3,711); seconds per chain 1.19 x (39.1 to 46.5) without flux, 1.39 x (46.3 to 64.2) with flux. Against global: 31 x fewer iterations (pressure only), 5.9 x fewer (flux).
- Coverage does not improve without flux (0.91 to 0.90; with flux 0.84 to 0.86); err/sd stays near 1 in both pressure-only DD runs (0.99, 1.00): overlap narrows the error and the width together.
- IACT of i-16-DD-H (`post/iact.json`, per block, 11 to 17 coefficients, 14,000 saved states, spacing 40): tau 110 to 912 iterations (block 7 slowest; blocks 0, 4, 7 above 800, blocks 12 to 14 below 180), largest 912, smallest ESS 39,296 of about 35.8 M iterations; every block has window reached, resolved (tau well above 80) and N D / tau above 600; held-out tau within 8% of the largest eigenvalue. ESS per CPU-second (smallest block) 0.82. The other cells have no IACT yet (needs the chains on the cluster).

## 2026-12-04 IACT job for the ell 0.1, 4 x 4 runs (g1mig)
- `cluster/slurm/dd_end_iact_t2026.sbatch`: runs `experiments/iact_ess.py` on i-16-DD, j-16-DD, j-16-DD-H (`--blocks`) and the global runs c, d (`--key theta --extra-thin 4`) side by side as five processes (8 CPUs, 48 GB, 3 h, g1mig; the same conda environment check as the other jobs; one thread per process; runs without chains.npz are skipped with a message). Writes `RUN/post/iact.json` for each; logs in `logs/iact_*`. Dry-run of the same commands on synthetic chains passes; not yet run on the real chains.
- Submit: `sbatch cluster/slurm/dd_end_iact_t2026.sbatch`. Push back only the small files: `git add --sparse -f runs/msm_local_kle_2026-11/dd_end/l0.1/*/*/post/iact.json`, then check `git diff --cached --name-only | grep chains.npz` prints nothing.

## 2026-12-04 IACT results, ell 0.1, 4 x 4, truth 2026 (PR #303; `post/iact.json`, tau in iterations, worst linear functional, DD per block)
| cell | tau (largest block) | held-out tau | smallest ESS | ESS per CPU-s | its to MPSRF<1.2 | its / tau | flags |
|---|---|---|---|---|---|---|---|
| c global, pressure only | 33,353 | 26,151 | 2,015 | 0.020 | 139,867 | 4.2 | N D / tau = 31 (< 50: estimate unreliable, tau probably too low); window 1478 of 1640 |
| i-16-DD | 189 | 189 | 189,173 | 4.7 | 227 | 1.2 | 11 of 16 blocks have tau <= 2 D = 80: floored by the saved spacing (upper bounds); the largest block is resolved |
| i-16-DD-H | 912 | 838 | 39,296 | 0.83 | 4,485 | 4.9 | all clear |
| d global, pressure + flux | 5,271 | 4,518 | 6,010 | 0.18 | 21,993 | 4.2 | all clear |
| j-16-DD | 184 | 184 | 95,628 | 2.0 | 375 | 2.0 | all clear |
| j-16-DD-H | 975 | 992 | 18,058 | 0.28 | 3,711 | 3.8 | all clear |
- Overlap raises the worst block tau 4.8 x (189 to 912, pressure only) and 5.3 x (184 to 975, flux); the sum of block taus rises 6.1 x and 6.0 x (a lower bound without flux, since 11 DD blocks sit at the spacing floor). The local dimension grows from 6 to 11 to 17 coefficients with the halo. Iterations to MPSRF < 1.2 are 4 to 5 tau for the global runs and the overlap runs, 1 to 2 tau without overlap: the extra cost of overlap is slower mixing, not a longer transient.
- Worst-direction ESS per CPU-second against global: DD 234 x (pressure only) and 11 x (flux); overlap 41 x and 1.5 x. With flux the overlap keeps most of its accuracy gain (error ratio 1.35 against 1.87) but loses most of the efficiency advantage. The global pressure-only tau is probably underestimated (N D / tau = 31), so these ratios are conservative. Targets differ (DD is biased), so efficiency is only read together with the error and sd ratios.
## 2026-12-04 Precision correction of the primal MSM posterior (no sampler change)
- `experiments/msm_precision_correction.py`: corrects MSM primal-raw samples towards the global-prior posterior in precision space on U = range(B) (58 of 64 directions): H = Cov(u)^-1 - diag(1/d_+), global Cov(u) = (I + H)^-1, mean = Cov_g(u) Cov(u)^-1 E[u]. Assumes the data do not inform the 6 null directions w (prior N(0, I_6) kept). Checks: prior-only draws (correction returns I to 0.05), split half, Gauss-Newton Hessian in (u, w) at 8 posterior samples.
- Chains: 16 primal_raw chains run locally with the exp2 settings (seed0 7, chains 0-15, 100k iterations, adapt 10k, sigma_rel 0.003, data seed 2026; 173 s per chain); burn 50k, 8,000 samples. Not committed (outside the repo); `chains_summary.json` copied. Reference: `exp1_global/post/fields.npz`.
- Log-kappa posterior sd relative to global: uncorrected 0.83 overall, 0.75 next to interfaces, 0.87 inside (matches the 64-chain exp2); corrected 1.00 overall, 1.05 next to interfaces, 0.98 inside (split halves 1.01 / 1.00). The variance is recovered on average.
- The mean is not: RMS difference from the global posterior mean 0.57 uncorrected, 0.59 corrected (about one global sd).
- The assumption fails: Gauss-Newton curvature along the 6 null directions is 0.95 to 386 (prior precision 1), coupling to U up to 513 in absolute value. Linearized, ignoring w inflates the field sd by 7% on average and up to 37%. The MSM mean error comes from the directions the primal chain cannot move in (w fixed at 0), not from the prior on U.
- Output `reports/msm_precision_correction/d4_16chains_local/` (figure, summary.json).
- Null space of the 4-mode basis: mostly global modes 55-64 (eigenvalues 3-5% of lambda_1) plus part of the leading modes (mode 1 weight 0.34; modes 2, 3, 5, 6 about 0.2 each), with 2.6 x more field variance next to the interfaces. Local spectrum of an 8 x 8 block: modes 2-3, 5-6, 7-8 are tied pairs, so 5 local modes keeps an arbitrary direction of a pair (rank B 61-63 depending on it); 6 modes gives rank B = 64 (p = 96), Sigma_11 still 0.49.
- Next: `cluster/slurm/msm_precision_correction.sbatch` (g1mig) applies the correction to the existing 64-chain runs exp2_primal_raw (4 modes) and exp2_6_primal_raw_d6 (6 modes, full rank, no assumption); re-samples with the same settings only if a chains.npz is missing. Writes `reports/msm_precision_correction/{d4,d6}_64chains/`. Submit: `sbatch cluster/slurm/msm_precision_correction.sbatch`.
## 2026-12-04 MSM vs global prior moments (Monte Carlo, no data)
- `experiments/msm_prior_moments.py`: 10,000 prior samples each from the global KLE (ell 0.1, 32 x 32, energy 0.966, r = 64) and from MSM with projection (primal 4 x 4, 4 local modes, p = 64, theta = B c; `MSMSetup`). Seed 2026; runs in about 10 s, no PDE solves.
- Figure `reports/msm_prior_moments/msm_prior_moments.{png,pdf}` (filled contours, jet, shared colorbar for global and MSM in each row): pointwise variance, pointwise mean, and the 1024 x 1024 sample covariance (cell index m = ix * n + iy), each with an MSM - global panel. Numbers in `summary.json`.
- MSM pointwise variance averages 0.78 of global (0.757 vs 0.967; exact ratio 0.783), from 0.30 at the interface crossings to 1.17 inside the blocks: lowest along the interfaces, higher than global in the block centres. Means are zero within Monte Carlo error (max |mean| 0.025). rank B = 58; Sigma_11 = 0.49.
- Check: largest entrywise gap between sample and exact covariance 0.038 (global) and 0.045 (MSM), Monte Carlo error at 10k samples.

## 2026-12-04 Precision correction on the dd_end truths (ell 0.1, pressure only): job
- `cluster/slurm/msm_precision_correction_dd_end.sbatch` (g1mig, no sampling): applies the correction to the 64-chain dd_end MSM runs `i-16_t2026/2027/2028` (4 x 4, 95% local energy = 6 local modes, p = 96, rank B = 64) against the global pCN runs `c_t<truth>`. Settings from their summary.json: data noise 3.64% per datum, sigma_rel 0.0016086679 (= 0.0364/sqrt(512)), data seed = truth, pilot step frozen, 1.5M iterations, saved every 40, burn 450k.
- `msm_precision_correction.py`: `--sigma-rel`, `--data-relerr`, `--data-seed` options (used by the Gauss-Newton check); `--primal-dim 0` = 95% local energy; uncorrected field moments now from the theta mean and covariance (no per-sample fields; same numbers, checked on the 16-chain run).
- Writes `reports/msm_precision_correction/dd_end_l0.1_p_t<truth>/`.
## 2026-12-04 Precision correction, 64 chains (results from msm_precision_correction.sbatch)
- `reports/msm_precision_correction/{d4,d6}_64chains/`: correction applied to the 64-chain exp2_primal_raw (4 local modes, rank B 58) and exp2_6_primal_raw_d6 (6 local modes, rank B 64, no assumption) runs; burn 50k; reference exp1_global.

| log-kappa posterior, vs global | sd ratio | interfaces | interior | mean RMS diff (in global sd) |
|---|---|---|---|---|
| 4 modes, uncorrected | 0.84 | 0.76 | 0.88 | 0.18 (0.31) |
| 4 modes, corrected | 1.02 | 1.06 | 0.99 | 0.10 (0.18) |
| 6 modes, uncorrected | 0.86 | 0.80 | 0.89 | 0.15 (0.26) |
| 6 modes, corrected | 1.00 | 1.00 | 1.00 | 0.08 (0.15) |

- With 6 local modes the correction recovers the global posterior sd everywhere (split halves 1.002 / 1.001); the 4-mode overshoot at the interfaces (1.06) is the cost of assuming the 6 null directions uninformed (Gauss-Newton curvature there 0.9-290).
- CORRECTION to the 16-chain entry above: the MSM mean is NOT far from the global mean. With 64 chains the uncorrected difference is 0.18 (4 modes) and 0.15 (6 modes), and the correction roughly halves it. The 16-chain value (0.57) was Monte Carlo error of 16 chains x 500 saved samples, not a null-space effect. The split halves of the 64-chain d6 run differ (0.15 vs 0.08), so ~0.1 is near the Monte Carlo floor of this comparison.
- The remaining d6 mean difference is mostly a small positive level shift (+0.05 to +0.2). Sampled data precision on U is about half the Gauss-Newton one (median diagonal 13 vs 30): the posterior is not Gaussian in theta, so the correction is approximate, but the sd and mean agree to Monte Carlo accuracy here.

## 2026-12-05 Gaussianity diagnostic for the covariance correction
- `experiments/msm_gaussianity_diagnostic.py`: the global posterior is the MSM posterior times the Gaussian tilt exp(-1/2 theta^T (I - Sigma^-1) theta); in u = V_+^T theta the tilt is diagonal, tau_i = 1 - 1/d_i. Reports skewness and excess kurtosis of the standardized u_i along the 8 largest |tau_i| (and all), with split-half differences as the Monte Carlo scale. No forward solves.
- Local 16-chain d4 run (8,000 samples): along the 8 largest-tilt directions (tau -1.45 to -2.38) |skew| <= 0.13, |excess kurtosis| <= 0.27; split halves differ by up to 0.38 / 0.54, so consistent with Gaussian. For scale, 8,000 independent Gaussian draws give 0.04 / 0.07 (MCMC samples are correlated). `reports/msm_precision_correction/d4_16chains_local/gaussianity.json`.
- `cluster/slurm/msm_gaussianity_diagnostic.sbatch` (g1mig, about 10 min): the five 64-chain runs (d4, d6, dd_end truths 2026-2028); writes `gaussianity.json` into each report folder.
## 2026-12-04 Precision correction on the dd_end truths: results (#309)
- `reports/msm_precision_correction/dd_end_l0.1_p_t{2026,2027,2028}/`: 64 chains each, 26,250 saved states per chain after burn 450k; 6 local modes (rank 64, no assumption); reference = global pCN `c_t<truth>` (posterior sd 0.52).
- Uncorrected / corrected log-kappa sd ratio to global: 0.82 / 0.99 (t2026), 0.84 / 1.00 (t2027), 0.83 / 0.99 (t2028); next to interfaces 0.77-0.79 -> 0.98-1.00. Mean RMS difference from global 0.17-0.26 -> 0.02-0.03 (about 0.05 global sd). Split halves within 0.01.
- More informative data than the variance recovery study (sampled data precision 1/3 to 1/2 of Gauss-Newton), yet the correction recovers the moments. The smaller mean difference than in d6_64chains (0.08) comes from the longer chains (26,250 vs 1,000 saved states per chain).
- In the paper: appendix "Covariance correction on three further data sets" (MSM-with-projection-paper PR #9).

## 2026-12-06 Corrected fields and pressure from the corrected Gaussian (branch `correction-pressure-samples`)
- `msm_precision_correction.py --n-pressure N`: draws N theta from the corrected Gaussian N(mu, Gamma) (Gamma = V+ Cg V+^T + V0 V0^T), solves for the pressure, and writes `fields_corrected.npz` (corrected and uncorrected log-kappa mean/sd, global mean, truth, pressure mean/sd and relative errors) plus `summary.json["pressure"]` (median relative error ||p_obs - d|| / ||d||, as in the chains; log-kappa RMS error against the truth for corrected, MSM and global).
- Check of the Gaussian route: the same N draws from the Gaussian fitted to the uncorrected MSM chains, and N actual MSM chain states; their pressure errors should agree.
- `msm_precision_correction.sbatch` now passes `--n-pressure 1000` (d4 and d6). Smoke test on stand-in prior chains (4 x 800 states, N = 20) runs end to end.
- Purpose: fill the "MSM + covariance correction" row of the paper's variance recovery results table (log-kappa error, pressure RE) and allow corrected maps in the figures.

## 2026-12-07 - Example-2 MSM study: precision x2 and global block arms (branch `ex2-precision-x2`)
- Question: does MSM help more when the data are more or less informative? Rerun of the whole study with the likelihood precision doubled on the same data (`--lik-scale 2`; `Ex2Data(lik_scale)` multiplies w, the data are unchanged: checked w ratio 2.0, identical d, Phi(truth) 0.50 -> 1.00). New warm-up per arm; runs straight to 1M (5M for g1, m2_1, m4_1). Output `runs/ex2_msm_2026-12_p2/`; `bash cluster/submit_ex2_p2.sh`.
- New arms gb16 / gb4: global pCN on consecutive blocks of 16 / 4 theta (eigenvalue order), cycled; the global counterparts of m2_s / m4_s; target 50%. In the x2 study, and at the original precision (`bash cluster/submit_ex2_extra_gb16_gb4.sh`, into `runs/ex2_msm_2026-12/`). Prior test 0.069 / 0.070 (Frobenius / 8, 4 chains x 5,000 sweeps); `test_scan_groups` extended.
- Convergence for this follow-up: MPSRF on the 64-dimensional native state (theta; all 64 local c for MSM).
- `run_ex2_post.py` now saves the median relative error over chains at 800 log-spaced iterations; `run_ex2_compare.py` overlays all arms (`compare/relerr_median_all.png`). Old arms need their post step rerun for it.
- End-to-end check here (4 chains, 12k iterations, x2: ga, m4_a): chains, post, compare (incl. the overlay) run. Manifests of earlier runs still match (lik_scale recorded only when != 1); `gen_ex2_sbatch.py` without options rewrites the original scripts unchanged.
- Drafts for the paper (not run on the real chains): `experiments/make_ex2_paper_figures.py` (fields figure, table), `experiments/ex2_extract_relerr.py` (per-chain traces, superseded for the overlay by the median in curves.npz).
- (same day) Precision x4 added at Aidan's request: `bash cluster/submit_ex2_p4.sh` -> `runs/ex2_msm_2026-12_p4/` (10 arms, same lengths). Note: the paper's likelihood (sigma_F^2 = 1e-3 on absolute pressures) corresponds to lik_scale 0.205 (or 0.41 without the 2) relative to ours, i.e. less informative than ours, not more.
- (same day) Correction: Aidan meant a likelihood 2 and 4 times WIDER (epsilon in sigma_R doubled / quadrupled), not a higher precision. The x2 / x4 jobs are replaced by K = 1/4 (`bash cluster/submit_ex2_p0_25.sh`, `runs/ex2_msm_2026-12_p0_25/`) and K = 1/16 (`bash cluster/submit_ex2_p0_0625.sh`, `runs/ex2_msm_2026-12_p0_0625/`); data unchanged. K = 1/4 is close to the paper's likelihood (K = 0.205).
- (same day) Shorter first runs for K = 1/4 and 1/16: 500k (2M for g1, m2_1, m4_1); extend from checkpoints if needed: `STUDY=p0_25 bash cluster/submit_ex2_extend.sh <N> <arm ...>` (the extend script now takes STUDY and the arms gb16, gb4). gb16 / gb4 at K = 1 stay at 1M, like the original arms.

## 2026-12-10 Limit of the projection (paper, Appendix A.1, Corollary 1)
- `experiments/projection_limit.py` -> `tables/projection_limit/{projection_limit.json,projection_limit.tex}`. 32x32 grid, ell = 0.1, 4x4 partition with 4 local modes, 200 draws of c (seed 0): projector V_r V_r^T of the Nystrom eigenvectors (= T_r T_r^+).
- ||Y_MSM - Y_proj|| / ||Y_MSM||: 0.40, 0.29, 0.23, 0.16, 0.07, 0.02, 0 at r = 64, 128, 256, 512, 768, 1000, 1024; jump across x = 1/4, projected / stitched: 0.25, 0.36, 0.52, 0.73, 0.97, 1.00, 1.00. Reproduces Table tab:projection-limit of the paper (PR #42 there).
- Floating point: 670 of 1024 eigenvalues above 1e-14 lambda_1, smallest computed eigenvalue -3.8e-17, so T_r cannot be formed far beyond r ~ 670; V_r V_r^T stays defined.

## 2026-12-10 Appendix figures and tables (paper Appendices A.7, A.9, A.10)
- `experiments/make_appendix_figures.py` -> `figures/appendix/`; reads only post-processed outputs already in the repo (no chains, no forward solves).
- A.7: `a7_reference.png`, `a7_fields_{eps,2eps,4eps}.png` (rows: mean and sd of log-kappa, mean and sd of pressure; columns: global pCN, MSM 2x2, MSM 4x4, all at once). Colour limits are shared by the three widths and the reference. `a7_stats.json`: sd ratios next to interfaces / inside. At sigma_R = 2 eps the 4x4 sd ratio is 0.73 next to interfaces and 0.82 inside; 2x2: 0.80 / 0.91. Pressure means differ by 0.2% rms.
- A.9: `a9_references.png`, truths 2026, 2027, 2028 (ell 0.1). Checked: the variance recovery study's truth (d4 / d6 runs, data seed 2026) is the same log-kappa field as truth 2026; only the noise and the likelihood differ.
- A.10 grid: `a10_grid_reference.png` (64x64), `a10_grid_posteriors.png` (mean and sd on the three grids, shared colour bars), `a10_grid_table.tex` (both observation arms, with ms per iteration = seconds per chain / 100,000: 0.23, 1.01, 3.59 on 16, 32, 64).
- A.10 smoothing (`runs/paper_msm_2026-11`): `a10_smooth_{reference,means,conv,sd}.png`, `a10_smooth_table.tex`; arms renamed E0-E7 -> Global / MSM unprojected / projected / smoothed with the update (all at once, one coefficient, one subdomain). Interface band for the sd ratio: cells within 0.1 of an interface (112 of 256), as in the smoothing.

## 2026-12-22 - A.12 redesign: grid study and interface/blocking comparison (submitted)

- Design: `docs/grid_and_comparison_redesign.md`. Code: `brho/a12study.py`, `experiments/run_a12.py`, `experiments/run_a12_post.py`; jobs from `cluster/slurm/make_a12_jobs.py`.
- Problem: Figure 20's true field (truth 2026) projected onto a grid-independent Gauss-Legendre Nyström KLE (ell = 0.1, r = 64, 96.6% energy; 0.17% residual), 512 observations at the black cells of the 32 x 32 chessboard (same locations on 64 x 64 and 128 x 128), eps = 0.0364, sigma_R = 1.609e-3. On 32 x 32: relative error at the truth 0.03869, Phi at the truth 289.26 (as Figure 20).
- First trial (seed-2026 draw as the truth, discarded): the draw is a different field in the new KLE basis (correlation -0.24 with Figure 20's). It did confirm the protocol: pilot beta 0.0253 at 25.7%, 64-chain MPSRF < 1.2 at 114,123, early stop at 228,246, 13 min; none of the 8-chain groups crossed by then. Fixed in PR #339.
- Submitted 2026-12-22 13:48 with `PART=cpu-preempt cluster/slurm/a12_submit_all.sh` (comparison arms depend on grid-n32). Job IDs:
  grid-n32 4348893, grid-n64 4348894, grid-n128 4348895,
  G-one 4348896, G-one64 4348897,
  U-all 4348898, U-one 4348899, U-one64 4348900, U-sub1 4348901, U-sub16 4348902,
  P-all 4348903, P-one 4348904, P-one64 4348905, P-sub1 4348906, P-sub16 4348907,
  A-all 4348908, A-one 4348909, A-one64 4348910, A-sub1 4348911, A-sub16 4348912.
- Results: pushed per run to `results/a12-*` branches (pilot.json, summary.json, post.json, fields.npz); raw chains stay on the cluster.
## 2026-12-22 - A.12 round 1 results and round 2 (submitted)

- Round 1 (truth fixed, PR #339): all 20 runs finished on cpu-preempt except grid-n128. Results in `runs/a12_2026-12/` (PR #342). Checks: the 32 x 32 posterior reproduces Figure 20's global run (mean within 0.06 posterior sd, sd ratio 1.006); 64 x 64 against 32 x 32: mean within 0.12 sd, sd ratio 0.98.
- Findings (64-chain MPSRF < 1.2): all at once U/P/A 88k/88k/105k; one subdomain 85k-143k; one coefficient 240k-352k (step per coefficient) and 607k-1.08M (shared step); G-one did not cross in 4M, G-one64 1.18M. Averaging is fastest at the one-coefficient blocking; projection gives the posterior mean closest to global (0.63 global sd against 1.0-1.2). Every MSM field loses variance (sd ratio 0.72-0.79).
- Problems found: (1) the pilot froze at the median over chains, which lands on the adapter's x1.25 lattice (grid-n32 0.0202 at 29.5%, grid-n64 0.0253 at 20.7%, grid-n128 0.0202); (2) the 64-chain early stop is too short for most 8-chain groups to cross; (3) per-subdomain steps at 50% were slower than one shared step, because 50% is above the optimum for 4-coefficient blocks (experiment three: 0.39), and the shared step put the most informed subdomains at 32-38% with 1.4-2.8x larger expected jumps.
- Round 2 (PR #343, #345): lattice-free freeze (geometric mean over chains of the second-half pilot average), `--stop-groups` (continue until all 8-chain groups cross, at most 4x the 64-chain crossing), one-subdomain arms at 39% in new `-t39` folders. grid-n128 round 1 cancelled (4348895) and rerun.
- Submitted 2026-12-22 19:50 on g1mig (`cluster/slurm/a12_round2_submit.sh`), job IDs:
  grid-n32 4351742, grid-n64 4351743, grid-n128 4351767 (`a12r2_grid-n128.sbatch`),
  U-sub1-t39 4351744, U-sub16-t39 4351745, P-sub1-t39 4351746, P-sub16-t39 4351747, A-sub1-t39 4351748, A-sub16-t39 4351749,
  resumed with --stop-groups: G-one64 4351750, U-all 4351751, U-one 4351752, U-one64 4351753, U-sub1 4351754, U-sub16 4351755,
  P-all 4351756, P-one 4351757, P-one64 4351758, P-sub1 4351759, P-sub16 4351760,
  A-all 4351761, A-one 4351762, A-one64 4351763, A-sub1 4351764, A-sub16 4351765.
