# Example-2 MSM study: pre-run checks

## kle
```
{
 "r": 64,
 "nq": 48,
 "energy": 0.9779794701467514,
 "lam_1": 0.06521815780958926,
 "lam_64": 0.0012174822445972604,
 "lam_64_over_65": 1.0801775587611728,
 "max_rel_diff_lam_nq32_vs_nq48": 5.3333432630251386e-05,
 "pointwise_var_min": 0.9047173969747495,
 "pointwise_var_max": 0.9898211343436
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
 "kle_energy": 0.9779794701467514,
 "n_obs": 512,
 "eps": 0.001,
 "seed": 2029,
 "sigma_p": 0.0006326960880453172,
 "likelihood_weight": 4879.024171989449,
 "data_norm": 14.316389816110638,
 "relerr_at_truth": 0.0009998558082795386,
 "phi_at_truth": 0.4998558186751647
}
```
## partitions
```
{
 "2x2": {
  "local_dim": 16,
  "p": 64,
  "local_energy": 0.9578348097620926,
  "tie_at_cut": false,
  "rank": 57,
  "null_dim": 7,
  "eig_max": 2.379294141656371,
  "eig_min_kept": 0.37914940013086074,
  "eig_first_dropped": 5.133911700543185e-16,
  "trace_over_r": 0.9619299363556478,
  "prior_var_ratio_min": 0.33543422455396416,
  "prior_var_ratio_mean": 0.9074722062451621,
  "prior_var_ratio_max": 1.1698581437263527,
  "truth_outside_range_norm": 2.898471000533672,
  "truth_outside_range_frac": 0.35179392470253634,
  "relerr_of_truth_projected_onto_range": 0.013444386236794318
 },
 "4x4": {
  "local_dim": 4,
  "p": 64,
  "local_energy": 0.8955314254246394,
  "tie_at_cut": false,
  "rank": 51,
  "null_dim": 13,
  "eig_max": 3.120447752709883,
  "eig_min_kept": 0.3029532803947172,
  "eig_first_dropped": 6.072833256550557e-16,
  "trace_over_r": 0.9597916059968521,
  "prior_var_ratio_min": 0.35491212957114027,
  "prior_var_ratio_mean": 0.7267265336930288,
  "prior_var_ratio_max": 1.3683472879257146,
  "truth_outside_range_norm": 3.6893660580667804,
  "truth_outside_range_frac": 0.4477866312937639,
  "relerr_of_truth_projected_onto_range": 0.01726670256324355
 }
}
```
## prior_test
```
{
 "ga": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.05821337702381001,
  "cov_rel_err_frobenius": 0.06926899623623299,
  "mean_abs_max": 0.03109232159177656
 },
 "g1": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.05821337702381001,
  "cov_rel_err_frobenius": 0.06926899623623299,
  "mean_abs_max": 0.03109232159177656
 },
 "m2_a": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.051454785411336766,
  "cov_rel_err_frobenius": 0.06066165254841326,
  "mean_abs_max": 0.02802398007467921
 },
 "m4_a": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.045902239241362525,
  "cov_rel_err_frobenius": 0.05385299730967038,
  "mean_abs_max": 0.04075738806652755
 },
 "m2_1": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.051454785411336766,
  "cov_rel_err_frobenius": 0.06066165254841326,
  "mean_abs_max": 0.02802398007467921
 },
 "m4_1": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.045902239241362525,
  "cov_rel_err_frobenius": 0.05385299730967038,
  "mean_abs_max": 0.04075738806652755
 },
 "m2_s": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.051454785411336766,
  "cov_rel_err_frobenius": 0.06066165254841326,
  "mean_abs_max": 0.02802398007467921
 },
 "m4_s": {
  "samples": 20000,
  "cov_rel_err_exact_draws": 0.045902239241362525,
  "cov_rel_err_frobenius": 0.05385299730967038,
  "mean_abs_max": 0.04075738806652755
 }
}
```
## solver
```
{
 "banded_ms": 0.3229508213698864,
 "splu_ms": 1.4684732481837273,
 "max_abs_diff": 8.659739592076221e-15
}
```
