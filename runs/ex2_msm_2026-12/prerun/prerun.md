# Example-2 MSM study: pre-run checks

## kle
```
{
 "r": 64,
 "nq": 48,
 "energy": 0.9779794701467512,
 "lam_1": 0.06521815780958917,
 "lam_64": 0.001217482244597261,
 "lam_64_over_65": 1.0801775587611708,
 "max_rel_diff_lam_nq32_vs_nq48": 5.333343263402185e-05,
 "pointwise_var_min": 0.9047173969747483,
 "pointwise_var_max": 0.9898211343435993
}
```
## data
```
{
 "n": 32,
 "ell": [
  0.2,
  0.06
 ],
 "r": 64,
 "nq": 48,
 "kle_energy": 0.9779794701467512,
 "n_obs": 512,
 "eps": 0.001,
 "seed": 2029,
 "sigma_p": 0.0006326960880453201,
 "likelihood_weight": 4879.024171989405,
 "data_norm": 14.316389816110703,
 "relerr_at_truth": 0.0009998558082795377,
 "phi_at_truth": 0.4998558186751639
}
```
## partitions
```
{
 "2x2": {
  "local_dim": 16,
  "p": 64,
  "local_energy": 0.9578348097620928,
  "tie_at_cut": false,
  "rank": 57,
  "null_dim": 7,
  "eig_max": 2.3792941416563718,
  "eig_min_kept": 0.37914940013086074,
  "eig_first_dropped": 4.1534981895313737e-16,
  "trace_over_r": 0.9619299363556475,
  "prior_var_ratio_min": 0.3354342245539638,
  "prior_var_ratio_mean": 0.9074722062451613,
  "prior_var_ratio_max": 1.1698581437263502,
  "truth_outside_range_norm": 2.8984710005336654,
  "truth_outside_range_frac": 0.35179392470253557,
  "relerr_of_truth_projected_onto_range": 0.01344438623679674
 },
 "4x4": {
  "local_dim": 4,
  "p": 64,
  "local_energy": 0.8955314254246391,
  "tie_at_cut": false,
  "rank": 51,
  "null_dim": 13,
  "eig_max": 3.1204477527098677,
  "eig_min_kept": 0.3029532803947174,
  "eig_first_dropped": 5.882040550539309e-16,
  "trace_over_r": 0.9597916059968506,
  "prior_var_ratio_min": 0.3549121295711405,
  "prior_var_ratio_mean": 0.726726533693028,
  "prior_var_ratio_max": 1.3683472879257088,
  "truth_outside_range_norm": 3.689366058066804,
  "truth_outside_range_frac": 0.4477866312937668,
  "relerr_of_truth_projected_onto_range": 0.0172667025632453
 }
}
```
## prior_test
```
{
 "ga": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.05821337702381002,
  "cov_rel_err_frobenius": 0.06926899623623299,
  "mean_abs_max": 0.03109232159177656
 },
 "g1": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.05821337702381002,
  "cov_rel_err_frobenius": 0.06926899623623299,
  "mean_abs_max": 0.03109232159177656
 },
 "m2_1": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.05145478541133679,
  "cov_rel_err_frobenius": 0.06066165254841326,
  "mean_abs_max": 0.028023980074679683
 },
 "m4_1": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.04590223924136262,
  "cov_rel_err_frobenius": 0.05385299730967042,
  "mean_abs_max": 0.040757388066527095
 },
 "m2_s": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.05145478541133679,
  "cov_rel_err_frobenius": 0.06066165254841326,
  "mean_abs_max": 0.028023980074679683
 },
 "m4_s": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.04590223924136262,
  "cov_rel_err_frobenius": 0.05385299730967042,
  "mean_abs_max": 0.040757388066527095
 }
}
```
## solver
```
{
 "banded_ms": 0.3093718320000107,
 "splu_ms": 1.288107949999926,
 "max_abs_diff": 1.1879386363489175e-14
}
```
