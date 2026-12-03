| arm | method | n_iter | beta | ar_target | ar | mpsrf_final | first_below_1p2 | stays_below_1p2 | mpsrf_native_final | relerr_tail_median | relerr_tail_q05 | relerr_tail_q95 | logk_rmse_vs_truth | logk_sd_mean | tail_start |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ga | global pCN, all 64 at once | 200000 | 0.0172 | 0.25 | 0.256 | 1.34 | None | None | 1.34 | 0.00671 | 0.00568 | 0.00784 | 0.623 | 0.605 | 10000 |
| g1 | global pCN, one theta at a time | 200000 | 0.248 | 0.5 | 0.511 | 5.69 | None | None | 5.69 | 0.00694 | 0.00578 | 0.00858 | 0.673 | 0.78 | 10000 |
| m2_a | MSM 2x2, all 64 at once | 200000 | 0.0177 | 0.25 | 0.256 | 1.27 | None | None | 1.31 | 0.00716 | 0.00617 | 0.00826 | 0.664 | 0.541 | 10000 |
| m4_a | MSM 4x4, all 64 at once | 200000 | 0.0201 | 0.25 | 0.257 | 1.2 | None | None | 1.27 | 0.00724 | 0.00633 | 0.00824 | 0.596 | 0.469 | 10000 |
| m2_1 | MSM 2x2, one coefficient at a time | 200000 | 0.251 | 0.5 | 0.511 | 5.24 | None | None | 5.27 | 0.00718 | 0.00617 | 0.00833 | 0.63 | 0.592 | 10000 |
| m4_1 | MSM 4x4, one coefficient at a time | 200000 | 0.247 | 0.5 | 0.511 | 2.72 | None | None | 2.83 | 0.00726 | 0.00635 | 0.00829 | 0.661 | 0.491 | 10000 |
| m2_s | MSM 2x2, one subdomain at a time | 200000 | 0.0213 | 0.5 | 0.503 | 1.36 | None | None | 1.46 | 0.00717 | 0.00616 | 0.0083 | 0.645 | 0.54 | 10000 |
| m4_s | MSM 4x4, one subdomain at a time | 200000 | 0.0608 | 0.5 | 0.505 | 1.33 | None | None | 1.34 | 0.0072 | 0.00629 | 0.00822 | 0.6 | 0.462 | 10000 |
