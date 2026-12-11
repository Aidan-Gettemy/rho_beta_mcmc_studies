# Paper figures (beta-rho paper)

Every figure in the beta-rho paper can be rebuilt from this repository. Scripts are in
`reports/paper_figures/`, and they share one style module (`paper_style.py`). Outputs go to this folder as a
vector PDF plus a 300 dpi PNG preview.

## Style

All figures follow the style set by Figures 1 and 2:

- Computer Modern serif text at 8 to 9.5 pt.
- Boxed legends.
- Jet colormap, with filled contours or bicubic interpolation for fields.
- No titles on line plots. The caption says what each panel shows.
- Drawn at the size they print: full width is 7.0 in and half width is 3.45 in (the paper's text width is
  7.5 in). Include them unscaled with `\includegraphics{fig_xxx.pdf}`, so the text prints at its design size.

## Rebuild everything

```bash
pip install -r requirements.txt            # numpy, scipy, matplotlib
python reports/paper_figures/make_all.py   # builds what the data allows and lists what is still missing
```

## Figures whose chains live only on the cluster

Figures 5, 6, 7, 13 (bottom) and 14 need the raw chain checkpoints. These are git-ignored and stay on the
cluster. Run this once where the chains are, then commit the small `.npz` files it writes to
`paper_figures/data/`:

```bash
python reports/paper_figures/extract_cluster.py      # about 1 MB in total; no PDE solves
git add paper_figures/data/*.npz && git commit -m "paper figure data" && git push
```

The default inputs are `runs/cluster_kle/results/e1_blocked` (naive block-pCN) and
`runs/cluster_kle_sig2e3/results/e4_sampler_ab` (curve sampler, moves A+B). Use `--e1-root/--e1-exp` and
`--e4-root/--e4-exp` to point elsewhere, and `--only` to run a single part. A plotting script never draws a
stand-in: if its data file is missing, it stops and says which file to make.

## Figure by figure

Figure numbers follow the current `main_2 (1).tex`.

| Fig. | Label | Script | Output | Data | Where |
|---|---|---|---|---|---|
| 1 | fig:grid_beta_rho | `reports/grid_figure_paper/fig_grid_paper.py` | `runs/e2_grid_2026-09/figures/e2_grid/fig_grid_paper.pdf` | `runs/e2_grid_2026-09/results/e2_grid/{grid,truth}.npz` | repo |
| 2 | fig:curve | `reports/curve_figure_paper/fig_curve_paper.py` | `runs/cluster_kle_sig2e3/figures/e4_sampler_ab/fig_curve_paper.pdf` | `runs/cluster_kle_sig2e3/results/e4_sampler_ab/{curve,truth}.npz`, `tables/e4_sampler_ab/e4_stats.csv` | repo |
| 3 | fig:e1_psrf | `fig_psrf.py` | `fig_psrf.pdf` | `runs/cluster_kle/tables/e1_blocked/mpsrf_all_burn_matched.csv`, `runs/cluster_kle_sig2e3/tables/e4_sampler_ab/mpsrf_all.csv` | repo |
| 4 | fig:mpsrf-naive-vs-curve | `fig_mpsrf.py` | `fig_mpsrf.pdf` | `mpsrf_theta[_burn_matched].csv`, `mpsrf_summary.json`, `mpsrf_burn_matched.json` (same folders) | repo |
| 5 | fig:e4_ppc | `fig_e4_checks.py` | `fig_ppc.pdf` | `data/e4_ppc.npz` | cluster |
| 6 | fig:e4_posteriors | `fig_e4_checks.py` | `fig_posteriors.pdf` | `data/e4_posteriors.npz` | cluster |
| 7 | fig:field-naive-vs-curve | `fig_field.py` | `fig_field.pdf` | `data/field_e1.npz`, `data/field_e4.npz` | cluster |
| 8 | fig:beta-overlay | `fig_beta_curves.py` | `fig_beta_overlay.pdf` | `runs/juno_external_2026-10/results/e3_external/curve_external.npz` | repo |
| 9 | fig:beta-models | `fig_beta_curves.py` | `fig_beta_models.pdf` (one 2x2 figure) | same | repo |
| 10 | fig:tracer-re-trace | `fig_glam_traces.py` | `fig_re_trace.pdf` | `runs/cluster/tables/e6_glam_s80k_*/re_trace.npz` | repo |
| 11 | fig:tracer-mpsrf-trace | `fig_glam_traces.py` | `fig_mpsrf_blocks.pdf` | `runs/cluster/tables/e6_glam_s80k_*/mpsrf_curves.csv` | repo |
| 12 | fig:tracer-qoi-plots | MATLAB cylinder plots (unchanged) | `tracer_cylinder_*.png` | not in this repo | |
| 13 top | fig:beta_methods | `fig_beta_methods.py` | `fig_beta_methods.pdf` | `runs/cluster_kle_sig2e3/tables/e4_sampler_ab/{frozen_beta_pcn,frozen_rho}.json` | repo |
| 13 bottom | fig:beta_methods | `fig_beta_upgrade.py` | `fig_beta_upgrade.pdf` | `data/e4_beta_upgrade.npz` | cluster |
| 14 top | fig:rho-beta-joint | `fig_rho_beta.py` | `fig_e1_plane.pdf` | `data/e1_plane.npz` | cluster |
| 14 bottom | fig:rho-beta-joint | `fig_rho_beta.py` | `fig_rho_beta_joint.pdf` | `data/rho_beta_joint.npz` | cluster |

Scripts whose panel titles were removed print the numbers the captions should quote (`caption: ...`
lines), such as residual mean and sd, medians and intervals, coverage, corr and sd of log beta, and the
weight ESS.

## Notes per figure

- **3:** The two runs sit side by side on a shared R-hat axis. The theta modes are grey. log beta, log rho and
  the maximum each get a dot where they cross 1.2 and a dashed line to the top of the plot. The legend gives
  each crossing in millions of solves, or "not reached".
- **4:** The y label is R-hat. The dashed vertical line marks where the curve sampler first crosses 1.2
  (from `mpsrf_summary.json`, 0.91M solves), labelled in the plot. The grey dashed line is the common
  burn-in end.
- **7:** One reference field. Each sampler gets one row: mean, sd and the y = 0.52 slice. The reference and
  both means share one colour scale, and the two sds share another. Only the top slice has a legend.
- **9:** One 2x2 figure with shared axes and one legend, ready for an appendix.
- **11:** Same computation as `reports/glam_study80k/mpsrf_blocks_fig.py`. The y label is R-hat.
- **14:** Panel tags (a) to (c) replace the old titles. The corr and sd values go in the caption.
