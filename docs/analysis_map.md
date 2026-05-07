# Analysis Map

## Main Pipeline

| Stage | Purpose | Important files |
| --- | --- | --- |
| Raw correlator checks | Inspect raw 2pt/3pt data and autocorrelation behavior | `scripts/preprocessing/check3pt.py`, `scripts/preprocessing/check3pt2.py`, `scripts/preprocessing/check_3pt_data.py` |
| Averaging | Average source positions/configurations into reusable correlator files | `scripts/preprocessing/faverage_2pt.py`, `scripts/preprocessing/faverage_3pt.py`, `scripts/preprocessing/average_pdf.py` |
| 2pt/GEVP fitting | Fit kaon 2pt functions, build bootstrap fit results used by later 3pt/Ruv stages | `scripts/fitting/kaonDA_2pt.py`, `scripts/fitting/AICfit2pt.py`, `src/hope/function_kaon.py` |
| Hadronic tensor / Ruv | Build \(R_{uv}\), split real/imag and even/odd channels | `src/hope/function_kaon.py`, `scripts/fitting/Ruv.py`, `scripts/fitting/ExcitedStateContamination.py` |
| diffR model fitting | Compare tree, one-loop and running-\(\mu\) models channel by channel | `src/hope/diffR_functions.py`, `scripts/aic/run_diffR_global_fit.py`, `scripts/aic/run_diffR_compare.py` |
| AIC scan | Scan fit subsets/ranges and save per-channel AIC pickle/plot outputs | `scripts/aic/AIC_plot.py`, `scripts/aic/AIC_plot_batch.py` |
| AIC reweight | Drop tiny relative AIC weights, re-normalize, and visualize weighted fits | `scripts/aic/AIC_reweight_plot.py`, `scripts/aic/AIC_reweight_plot_batch.py` |
| Moment summary | Convert fit parameters to Mellin moments, produce CSV and summary figures | `scripts/aic/plot_aic_moment_summary.py`, `scripts/aic/fit_third_moment_from_aic_ranges.py` |
| LCDA visualization | Reconstruct/compare kaon LCDA curves from moments | `scripts/plots/kaon_lcda_lattice_plot.py`, `scripts/plots/kaon_lcda_mellin_comparison.py`, `scripts/plots/kaon_lcda_third_moment_effect.py` |

## Core Modules

`src/hope/function_kaon.py`
: Legacy core utilities. Contains `Pair`, bootstrap helpers, GEVP helpers, covariance fits, AIC subset/range scans, data folding, and 3pt-to-\(R_{uv}\) routines.

`src/hope/function_Lattice.py`
: Faster compatibility layer for the same fitting API. It re-exports `function_kaon` helpers and overrides expensive covariance fit routines.

`src/hope/diffR_functions.py`
: The cleanest current model layer. It defines ensemble metadata, `RunConfig`, data loaders, channel specs, tree/one-loop/running-\(\mu\) channel models, fit dispatch, and plotting helpers.

`src/hope/Toolbox.py`
: Older generic lattice/statistics helper module used by the early 2pt/3pt scripts.

## Data Directories Expected By Scripts

The scripts still expect several historical relative paths. Keep these as symlinks or local copies at repo root when running analyses:

| Path | Role |
| --- | --- |
| `B451/`, `B452/`, `N304/`, `N305/`, `N450/` | Raw ensemble correlator data |
| `kaon_result/` | 2pt/GEVP fit pickle/text results |
| `reweightingfactors/` | Reweighting factor tables |
| `Vuv_fittingresults*` | Intermediate \(R_{uv}\)/channel data |
| `OneLoopfitting2/` | AIC scan/reweight/model comparison outputs |
| `results/` | Suggested local output directory for new runs |

## Cleanup Notes

- Files with spaces or shell-hostile names were renamed only in this organized copy.
- Large binary work-session files (`*.spydata`) and generated fit artifacts (`*.pickle`, `*.pkl`, `*.npz`) are intentionally ignored by git.
- `scripts/legacy/` keeps old or exploratory scripts so history is not lost, but new work should start from `src/hope/` plus `scripts/aic/`.

