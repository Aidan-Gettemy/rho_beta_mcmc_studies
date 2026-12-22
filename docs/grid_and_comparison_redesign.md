# Redesign of the grid study and the interface-treatment comparison (Appendix A.12)

Agreed design, 2026-12-22 (all decisions in section 8 settled). Implemented in `brho/a12study.py`,
`experiments/run_a12.py`, `experiments/run_a12_post.py` and `cluster/slurm/a12_*.sbatch`. Replaces the 16 x 16, ell = 0.2, r = 20, 2 x 2 studies of
`docs/grid_arms_experiment.md` and `docs/paper_msm_experiment.md` in the paper's appendix.

## 1. Why we are redoing them

The paper now separates three things that the old appendix studies could not show:

- **Blocking.** The original MSM (Ali et al. 2024) moved one or two local coefficients per proposal. The paper
  shows that moving a whole subdomain, or every subdomain at once, is much faster, and that this blocking changes
  the analysis (optimal acceptance rate, step size). The old smoothing study ran on a 2 x 2 partition with r = 20,
  where localization is weakest, so it could not test this.
- **Re-proving the speed-up.** The comparison should show that projection keeps the speed-up of the averaging
  approach *at the original blocking* (one coefficient at a time), and then how much the newer blockings add.
- **Number of chains.** Convergence counts depend on how many chains enter the MPSRF. We report 64 chains and
  8 independent groups of 8 chains.

Both studies move to the paper's main setting: the 32 x 32, ell = 0.1, r = 64 problem with truth 2026 (the
covariance-correction data sets, Figure 20).

## 2. Shared problem

| Item | Setting | Status |
|---|---|---|
| Domain, forward model | unit square, p = 1 left, p = 0 right, no flow top and bottom | as Figure 20 |
| Prior | squared exponential, ell = 0.1, sigma_Y^2 = 1, global KLE r = 64 | as Figure 20 |
| KLE construction | Nystrom on a fixed Gauss-Legendre rule, extended to the cell centres of each grid (`build_kle(method="nystrom", nq=...)`, as `GridKle`) | **change**, see D1 |
| Truth | theta* = `default_rng(2026).standard_normal(64)`, the same 64 coefficients on every grid | as Figure 20 |
| Observations | the 512 black cells of the 32 x 32 checkerboard. On the 64 x 64 and 128 x 128 grids, the same 512 locations: the fine cell closest to the centre of each of those 32 x 32 cells (`centre_cell_indices` with base 32, lower-left tie break, since the centre of a 32 x 32 cell is a vertex of the finer grids) | as Figure 20, kept fixed on the finer grids |
| Noise | eq. (noise) of the paper with epsilon = 0.0364 | as Figure 20 |
| Likelihood | eq. (likelihood) with sigma_R = epsilon / sqrt(512) = 1.609e-3, matched to the noise | as Figure 20 |
| Data seed | noise vector from the same stream as the truth (as `GridData`) | |

## 3. Study A: grid study (global pCN only)

**Grids.** 32 x 32, 64 x 64, 128 x 128 (3.2, 6.4, 12.8 cells per ell). Same field, same 512 observation
locations, same noise vector on every grid.

**Sampler.** Global pCN, all 64 coefficients at once, 64 chains.

**Protocol** (same as Study B, section 4.3):
1. Pilot: adapt one step size to 25% acceptance (20,000 iterations, chains from prior draws).
2. Freeze beta = median over chains of the pilot's final step size.
3. Production: restart 64 chains from new prior draws, run with the frozen beta, count MPSRF from iteration 0.

**Outputs.**
- **Figure (as current Fig. 23).** Reference log kappa and its pressure on the 128 x 128 grid, observation
  locations marked.
- **Figure (as current Fig. 24).** Posterior mean (top) and sd (bottom) of log kappa on the three grids, one
  colour bar per row.
- **Table (as current grid table, fixed-observation rows only).** Grid, cells per ell, observations, frozen beta,
  acceptance, iterations to MPSRF < 1.2 (64 chains), mean posterior sd of theta, error of the posterior mean of
  theta, ms per iteration.

**Existing data.** `runs/msm_local_kle_2026-11/dd_end/l0.1/p/c_t2026` is the global 32 x 32 truth-2026 run with
exactly these data (512 cells, epsilon = 0.0364, sigma_R = 1.609e-3). Locally we have only its summary and its
posterior mean/sd fields (`post/fields.npz`); the chains are on Ganymede scratch. It used the 32 x 32 midpoint KLE,
adapted to 25% during its first 50k-iteration pilot (the same target as now), and ran 1.5M iterations (MPSRF < 1.2 by about
142k). With the new KLE (D1) it is a cross-check only: its posterior should be close to the new 32 x 32 run's, and
its 142k crossing sets the iteration caps of section 6.

## 4. Study B: interface treatments and blocking (32 x 32)

### 4.1 Fields built from the local coefficients (MSM 4 x 4, 4 local modes per subdomain, p = 64)

| Field | Definition |
|---|---|
| Unprojected | stitched field E c, discontinuous across interfaces |
| Projected | T B c, B = T^+ E (Section 2.3 of the paper) |
| Averaged | the smoothing of Ali et al.: every cell within H = ell/2 = 0.05 of an interior interface is replaced by the plain average of the field over the disc of radius 0.05 around it. One-coefficient and one-subdomain updates average the new field of the moving subdomain with the **stored** field of the others (history-dependent state, as in the original method) |

On 32 x 32, h = 1/32, so the band is the 2 cells on each side of every interface and the averaging disc
reaches about 1.6 cells.

### 4.2 Arms (18)

| Arm | Field | Update | Step sizes | Target AR |
|---|---|---|---|---|
| G-all | global KLE | all 64 at once | one | 25% (the 32 x 32 run of Study A) |
| G-one | global KLE | one coefficient at a time (cyclic) | **one shared** | 50% |
| G-one64 | global KLE | one coefficient at a time | **one per coefficient** | 50% each |
| U-all, P-all, A-all | unproj. / proj. / averaged | all 64 at once | one | 25% |
| U-one, P-one, A-one | " | one coefficient at a time | **one shared** | 50% |
| U-one64, P-one64, A-one64 | " | one coefficient at a time | **one per coefficient** | 50% each |
| U-sub1, P-sub1, A-sub1 | " | one subdomain (4 coefficients) at a time | **one shared** | 50% |
| U-sub16, P-sub16, A-sub16 | " | one subdomain at a time | **one per subdomain** | 50% each |

Cyclic order: subdomain-major for the local coefficients, eigenvalue order for the global ones. The one-coefficient
and one-subdomain updates each come in two versions, one step size shared by every block and one step size per
block, to show whether a single step size can serve blocks that the data inform very unevenly.

### 4.3 Adaptation and convergence protocol (all arms, both studies)

Targets follow Section 3 of the paper: 50% for every sampler that updates part of the state (one coefficient or
one subdomain at a time), as in experiment one, and 25% for all-at-once samplers (D7).

1. **Pilot.** 64 chains from prior draws. Multiplicative `StepAdapter` toward the arm's target. Length: 20,000
   iterations for all-at-once arms, 50,000 for one-coefficient and one-subdomain arms (each block is proposed
   every 64 or 16 iterations). Step sizes capped at 0.95 (see risk R1).
2. **Freeze.** Each step size = median over the 64 chains of its final pilot value.
3. **Production.** Restart 64 chains from **new** prior draws with the frozen step sizes and no adaptation.
4. **MPSRF.** The group's convention (`brho/mpsrf.py`): window from iteration 0, growing; state saved every 50
   iterations; interpolated first crossing below 1.2. Computed on the **64 common global coordinates**
   (L2 projection of the field onto the global KLE), so every arm is measured in the same space, plus each arm's
   native state as a secondary column.
5. **8 x 8 analysis.** Split the 64 production chains into 8 fixed groups of 8 (chains 1-8, 9-16, ...). Compute the
   crossing for each group. Report the median and range of the 8 crossings next to the 64-chain crossing.
6. **Posterior summaries.** From the second half of the production run after the 64-chain crossing.

### 4.4 Results to report

1. **Table B1, one coefficient at a time** (G-one, U-one, P-one, A-one, and the one64 versions). Step size, acceptance (overall, and the
   range over coefficients), iterations to MPSRF < 1.2 (64 chains), relative error, sd ratio to G-all (all cells /
   interface cells), error of the posterior mean against the truth. Answers: is projection as fast as averaging at
   the original blocking, does skipping projection save anything, and does a step size per coefficient help?
2. **Table B2, all arms.** The same columns for all 18 arms (the current smoothing results table, extended).
3. **Table B3, 8 x 8 chains.** For every arm: 64-chain crossing, and median (range) of the eight 8-chain crossings.
4. **Table B4, local step sizes** of the three sub16 arms, shown as 4 x 4 grids matching the subdomain layout,
   with the range of the per-coefficient step sizes of the one64 arms.
5. **Figure (current Fig. 26, remade with the one-coefficient arms).** Posterior mean of log kappa (top) and its
   difference from G-one (bottom) for G-one, U-one, P-one, A-one.
6. **Figure (new, same layout, all-at-once arms).** G-all, U-all, P-all, A-all.
7. **Figure (current Fig. 28, extended).** Posterior sd of log kappa of all 18 arms, one shared colour bar, laid
   out by field (rows) and update (columns).
8. **Figure (current Fig. 27, updated).** Iterations to MPSRF < 1.2 for all arms, with the 8 x 8 range as error bars.

## 5. Code changes

| Change | Where |
|---|---|
| Parameterise grid size, ell, r, partition, local modes, averaging radius (default ell/2) | `brho/msmpaper.py` (`PaperSetup`), `brho/gridstudy.py` (`GridSetup`) |
| Separate noise level epsilon and likelihood level sigma_R | `GridData` (now one `eps` for both) |
| 128 fixed observations at ell = 0.1 (centre cells of the 16 x 16 checkerboard) | `obs_index` (already exists as arm `fixed`) |
| Per-arm acceptance target (all at once / 50%) | `run_chain` (now a fixed `target=0.25`) |
| Shared step size for subdomain blocks (`sub1`) besides one per block (`sub16`) | `run_chain` / `StepAdapter` groups |
| Subdomain scan for the unprojected and projected fields | `EXPS` (now only for the averaged field) |
| Pilot -> freeze -> restart from new prior draws | new driver, reusing the `step_from` mechanism of the dd_end runs |
| 8 x 8 MPSRF split | post-processing (`run_paper_post.py`) |
| Optional early stop (section 7) | driver |
| Figures and tables of section 4.4 | `paper/` scripts, same styles as the current Figs. 23-28 |

## 6. Compute (estimates, to be checked by a 1,000-iteration timing run per grid)

Forward solve: about 1.0 ms (32 x 32, measured on `c_t2026`), 3.6 ms (64 x 64, measured at ell = 0.2),
roughly 15-20 ms (128 x 128, extrapolated). One process per chain, 64 cores per job.

| Job | Iterations per chain (cap) | Wall time per job (64 cores) |
|---|---|---|
| Grid 32 / 64 / 128, pilot + production | 20k + 300k (global crossed at 142k on these data) | about 6 min / 20 min / 1.5-2 h |
| Study B all-at-once arms (3 MSM; G-all is the Study A run) | 20k + 300k | about 6 min each |
| Study B one-coefficient arms (8) | 50k + up to 4M | about 35-70 min each |
| Study B subdomain arms (6) | 50k + 1M | about 18 min each |

Iteration caps are guesses. The old 16 x 16 study needed 4x more iterations one coefficient at a time than all at
once, with 20 coefficients. With 64 coefficients the factor may be larger. The early stop (section 7) removes
most of the risk of a wrong cap.

### 6.1 Cluster plan

Four g1mig nodes on Ganymede 2. Every run is one job on one whole node (64 cores, one chain per core), so four
runs at a time and Slurm queues the rest: 20 jobs (3 grid runs, 17 comparison arms; G-all is the 32 x 32 grid run).
`cluster/slurm/make_a12_jobs.py` writes the scripts and `cluster/slurm/a12_submit_all.sh` submits them, with the
comparison arms after grid-n32 (`--dependency=afterok`), whose fields are their reference for the sd ratios.
Submit grid-n32 first and check its log: it is also the first test of the early stop on a converging run.

## 7. Early stopping: implemented

Implemented in `experiments/run_a12.py`. It is most useful for the 128 x 128 grid and the one-coefficient arms, where a fixed cap is
either wasteful or too short.

- Run each chain in segments of 10,000 iterations. After each segment, the driver gathers the saved states of all
  64 chains and computes the MPSRF curve in the 64 common coordinates.
- Stop when the MPSRF has crossed 1.2 **and** the run has reached max(2 x crossing, crossing + 50,000)
  iterations. The extra length guards against a transient dip below 1.2 and leaves post-crossing samples for the
  posterior summaries (section 4.3, step 6).
- The reported crossing is computed afterwards from the saved states exactly as now, so the stopping rule does not
  change the number we report.
- Requires a resumable chain state (RNG state, current coefficients, stored averaged field for the history-dependent
  arms) and a per-job hard cap.

## 8. Decisions for review

- **D1. KLE.** Settled: one grid-independent Gauss-Legendre Nystrom KLE on all three grids, so the truth is the
  same continuous field. Its 32 x 32 field differs slightly from Figure 20's midpoint-rule field, so `c_t2026` is a
  cross-check only, and the 32 x 32 global run is rerun. The local KLEs of Study B are built the same way (Nystrom
  on a Gauss-Legendre rule over each subdomain, extended to its cell centres), and B = T^+ E uses this global T.
- **D1b. One run, two uses.** The 32 x 32 global pCN run of Study A (all at once, 25%, 64 chains, pilot -> freeze ->
  restart) is exactly arm G-all of Study B: same data, same KLE, same protocol. It is run once and used in both.
- **D2. Likelihood.** Settled: with the 512 observations, Figure 20's sigma_R = 1.609e-3 is matched to the noise.
- **D3. Study B data.** Settled: the 32 x 32 grid-study data, which are Figure 20's 512-observation data, so the two
  appendix studies and the body's covariance-correction data sets share one problem.
- **D4. Local modes.** Settled: 4 per subdomain (p = 64 = r, as the original study and the body's MSM 4 x 4).
  Figure 20 used 6 (p = 96).
- **D5. One-coefficient step sizes.** Settled: both. The one arms share one step size, adapted so that the overall
  acceptance is 50%, and report the per-coefficient acceptance rates. The one64 arms adapt one step size per
  coefficient, each to 50%.
- **D7. All-at-once target.** Settled: 25%, the target of Section 3, experiment one and the variance recovery
  study, so the paper uses one protocol throughout.
- **D6. Restart.** Settled: production chains start from new prior draws (overdispersed, standard for MPSRF), not
  from the pilot's end states.

## 9. Risks

- **R1.** With one shared step size, strongly informed coefficients accept less than 50% and weakly informed ones
  more. The spread is reported in Table B1, and the one64 arms show what tuning each coefficient gains.
- **R2.** The averaged one-coefficient and one-subdomain arms carry a history-dependent state (Seiffert and
  Pereira 2025). Their MPSRF is still computed on the field's global coordinates, as before.
- **R3.** The finer grids observe only 512 of their 4,096 or 16,384 cells, so the data do not grow with the grid.
  This is intended: it isolates the effect of the discretization.
