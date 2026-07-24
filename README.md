# C2-Net Post-Correction — Exhaustive Feature Search

Code and data supporting the manuscript *"Exhaustive Feature-Subset Search for Data-Driven Post-Correction of Satellite Atmospheric Processors: A Case Study on Chlorophyll-a Retrieval in Inland Reservoirs"* (Frontiers in Artificial Intelligence).

The framework learns a data-driven correction of the C2-Net atmospheric processor outputs (C2RCC, C2X, C2XC) for chlorophyll-a retrieval, on 252 satellite–in-situ pairs from five reservoirs in the Guadiana Basin (Spain).

## Data

`resultados_todos.csv` — the matched dataset (252 rows after filtering). Columns:
`Embalse` (reservoir), `Fecha` (date), `Medicion` (in-situ Chl-a, µg/L), and the three raw processor estimates `C2RCC`, `C2X`, `C2XC`.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run each script from the repository root, e.g. `python evaluation/repeated_cv.py`. Scripts read the dataset from `data/`, write CSV results to `output/` and figures to `figures/` (both git-ignored). A fixed seed (`random_state=42`) is used throughout.

## Layout

```
data/               resultados_todos.csv  (252 matched satellite–in-situ pairs)
feature_selection/  exhaustive search, heuristics, stability selection
evaluation/         cross-validation, tuning, significance testing
diagnostics/        metric redundancy, ablations, the Zújar OoD case
plots/              figure-generation scripts
output/, figures/   generated results (git-ignored)
```

### feature_selection/
| Script | Produces |
|---|---|
| `rmse_vs_k_with_se.py` | Exhaustive best-subset-per-k with across-fold variance, and the RMSE-vs-k figure |
| `heuristic_fs_comparison.py` | Heuristic selectors (SFS, RFE, mutual information) vs the exhaustive optimum |
| `stability_selection.py` | Stability selection over the 17-feature pool (selection frequencies πⱼ) |
| `rf_exhaustive_curve.py` | RMSE-vs-k under Random Forest (model-dependence check) |

### evaluation/
| Script | Produces |
|---|---|
| `repeated_cv.py` | Per-reservoir and pooled repeated 5-fold CV; the metric basket (RMSE, MAE, R², MBE, MdAPE) |
| `hyperparameter_tuning.py` | Grid-search tuning of Huber, MLP and Random Forest |
| `corrected_significance.py` | CV-corrected significance tests (Nadeau–Bengio) for Huber/MLP/RF |
| `statistical_tests.py` | Bootstrap 95% CIs for CV and LORO |

### diagnostics/
| Script | Produces |
|---|---|
| `metric_correlation.py` | Spearman redundancy analysis of the seven-metric basket |
| `fs17_rescaling_ablation.py` | Ablation of the fold-wise rescaling step |
| `zujar_bloom_analysis.py` | Zújar sample-level out-of-distribution sensitivity |

### plots/
| Script | Figure |
|---|---|
| `fig_processor_comparison.py` | Raw processor estimates vs in-situ, per reservoir |
| `fig_scatter_cv.py` | In-distribution predicted-vs-observed (raw vs corrected) |
| `fig_stability.py` | Stability-selection frequencies (run `feature_selection/stability_selection.py` first) |
| `fig_remaining.py` | Leave-One-Reservoir-Out predicted-vs-observed |

## License

See `LICENSE`.
