#!/usr/bin/env python3
"""
Metric correlation analysis: do RMSE, MAE, MBE, R^2, slope, MdAPE and the
kurtosis of residuals carry redundant or complementary information?

Argument it supports in the paper: if we only sort feature subsets by RMSE,
we may overlook subsets that fail at calibration (slope), at extreme values
(kurtosis) or at relative error (MdAPE). The Spearman correlation between
metrics quantifies how much of each axis is *not* captured by RMSE.

Methodology
-----------
Sample many feature subsets from FS_17, evaluate each with Huber + 5-fold CV
(pooled out-of-fold predictions), and compute all seven metrics per subset.
Then report:

  - Spearman correlation matrix (rank-based, scale-free)
  - Pearson correlation matrix (linear)
  - PDF heatmap of the Spearman matrix (Figure 9 in the outline)

Pearson is reported alongside Spearman because the metrics live on different
scales; Spearman is the primary view.
"""

from __future__ import annotations

import warnings
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, linregress, spearmanr
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
OUT_DIR = SCRIPT_DIR.parent / "output" / "metric_correlation_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SUBSETS = 1500           # random subsets to evaluate
RELATIVE_ERROR_FLOOR = 1.0

ALL_FEATURE_NAMES = [
    "C2RCC", "C2X_r", "C2XC_r",
    "Mean_r", "Median_r",
    "C2X_r_x_C2RCC", "C2XC_r_x_C2RCC", "C2X_r_x_C2XC_r",
    "C2RCC_sq", "sqrt_C2RCC",
    "C2X_r_sq", "sqrt_C2X_r",
    "C2XC_r_sq", "sqrt_C2XC_r",
    "C2XC_r_div_C2RCC", "C2X_r_div_C2RCC", "C2X_r_div_C2XC_r",
]
N_FEATURES = len(ALL_FEATURE_NAMES)

METRIC_NAMES = ["RMSE", "MAE", "MBE", "R$^2$", "slope", "MdAPE", "kurt"]
METRIC_KEYS = ["rmse", "mae", "mbe", "r2", "slope", "mdape_pct", "kurt"]


# ----------------------------------------------------------------------------
# Data + features
# ----------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    for col in ["C2RCC", "C2X", "C2XC", "Medicion"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["C2RCC", "C2X", "C2XC", "Medicion"]).reset_index(drop=True)


def rescaling_params(df_subset: pd.DataFrame):
    sigma = df_subset["C2RCC"].std()
    mu = df_subset["C2RCC"].mean()
    c2x_s = sigma / df_subset["C2X"].std()
    c2x_o = mu - df_subset["C2X"].mean() * c2x_s
    c2xc_s = sigma / df_subset["C2XC"].std()
    c2xc_o = mu - df_subset["C2XC"].mean() * c2xc_s
    return dict(c2x_scale=c2x_s, c2x_offset=c2x_o,
                c2xc_scale=c2xc_s, c2xc_offset=c2xc_o)


def build_all_features(df: pd.DataFrame, params) -> np.ndarray:
    c2rcc = df["C2RCC"].values.astype(float)
    c2x_r = df["C2X"].values.astype(float) * params["c2x_scale"] + params["c2x_offset"]
    c2xc_r = df["C2XC"].values.astype(float) * params["c2xc_scale"] + params["c2xc_offset"]
    stacked = np.column_stack([c2rcc, c2x_r, c2xc_r])
    mean_r = stacked.mean(axis=1)
    median_r = np.median(stacked, axis=1)

    out = np.column_stack([
        c2rcc, c2x_r, c2xc_r,
        mean_r, median_r,
        c2x_r * c2rcc / 100.0,
        c2xc_r * c2rcc / 100.0,
        c2x_r * c2xc_r / 100.0,
        c2rcc ** 2,
        np.sqrt(np.abs(c2rcc)),
        c2x_r ** 2,
        np.sqrt(np.abs(c2x_r)),
        c2xc_r ** 2,
        np.sqrt(np.abs(c2xc_r)),
        c2xc_r / (c2rcc + 1e-5),
        c2x_r / (c2rcc + 1e-5),
        c2x_r / (c2xc_r + 1e-5),
    ])
    return out


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    residuals = y_pred - y_true
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    mbe = float(np.mean(residuals))
    r2 = float(r2_score(y_true, y_pred))
    slope = float(linregress(y_true, y_pred).slope) if np.std(y_true) > 0 else np.nan
    denom = np.maximum(np.abs(y_true), RELATIVE_ERROR_FLOOR)
    mdape_pct = float(np.median(np.abs(residuals) / denom) * 100.0)
    kurt = float(kurtosis(residuals, fisher=True, bias=False))
    return {"rmse": rmse, "mae": mae, "mbe": mbe, "r2": r2,
            "slope": slope, "mdape_pct": mdape_pct, "kurt": kurt}


def eval_subset(df: pd.DataFrame, feat_indices: np.ndarray) -> dict:
    """5-fold CV pooled OOF predictions, return seven metrics."""
    y = df["Medicion"].values
    n = len(df)
    oof = np.full(n, np.nan)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_idx, te_idx in kf.split(df):
        params = rescaling_params(df.iloc[tr_idx])
        X = build_all_features(df, params)[:, feat_indices]
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr_idx])
        Xte = sc.transform(X[te_idx])
        m = HuberRegressor(epsilon=1.35, max_iter=200)
        m.fit(Xtr, y[tr_idx])
        oof[te_idx] = m.predict(Xte)
    return compute_metrics(y, oof)


# ----------------------------------------------------------------------------
# Subset sampling
# ----------------------------------------------------------------------------
def stratified_random_subsets(rng: np.random.Generator, n_total: int) -> list[np.ndarray]:
    """Stratified by subset size k. Mix of small/medium/large subsets."""
    subsets = []
    # k=1..3 enumerated exhaustively (covers 17+136+680 = 833 subsets)
    import itertools
    for k in [1, 2, 3]:
        for combo in itertools.combinations(range(N_FEATURES), k):
            subsets.append(np.array(combo, dtype=int))
    # k>=4 sampled randomly
    remaining = n_total - len(subsets)
    if remaining > 0:
        ks_remaining = rng.integers(4, N_FEATURES + 1, size=remaining)
        for k in ks_remaining:
            subset = rng.choice(N_FEATURES, size=int(k), replace=False)
            subsets.append(np.sort(subset))
    return subsets


# ----------------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------------
def plot_correlation_heatmap(corr: np.ndarray, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(METRIC_NAMES)))
    ax.set_yticks(range(len(METRIC_NAMES)))
    ax.set_xticklabels(METRIC_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(METRIC_NAMES)
    for i in range(len(METRIC_NAMES)):
        for j in range(len(METRIC_NAMES)):
            val = corr[i, j]
            color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color=color, fontsize=9)
    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Spearman $\\rho$")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    df = load_data()
    print(f"Loaded {len(df)} samples")
    print(f"Feature pool: {N_FEATURES} features")

    rng = np.random.default_rng(SEED)
    subsets = stratified_random_subsets(rng, N_SUBSETS)
    print(f"Evaluating {len(subsets)} subsets ...")

    rows = []
    for i, ss in enumerate(subsets, 1):
        try:
            m = eval_subset(df, ss)
        except Exception as e:
            print(f"  subset {i} failed: {e}")
            continue
        m["k"] = int(len(ss))
        m["subset"] = "+".join(ALL_FEATURE_NAMES[j] for j in ss)
        rows.append(m)
        if i % 250 == 0:
            print(f"  {i}/{len(subsets)} done")

    df_m = pd.DataFrame(rows)
    df_m.to_csv(OUT_DIR / "subset_metrics.csv", index=False)

    # Drop rows with NaN/inf metrics for correlation
    mat = df_m[METRIC_KEYS].replace([np.inf, -np.inf], np.nan).dropna().values
    print(f"Computing correlations on {mat.shape[0]} valid subsets")

    sp = spearmanr(mat).statistic
    pr = np.corrcoef(mat, rowvar=False)

    sp_df = pd.DataFrame(sp, index=METRIC_KEYS, columns=METRIC_KEYS)
    pr_df = pd.DataFrame(pr, index=METRIC_KEYS, columns=METRIC_KEYS)
    sp_df.to_csv(OUT_DIR / "spearman_correlation.csv")
    pr_df.to_csv(OUT_DIR / "pearson_correlation.csv")

    plot_correlation_heatmap(
        sp, "Spearman correlation between regression metrics",
        OUT_DIR / "metric_correlation_spearman.pdf"
    )

    print("\nSpearman correlation matrix:")
    print(sp_df.round(3).to_string())
    print("\nPearson correlation matrix:")
    print(pr_df.round(3).to_string())
    print(f"\nFiles written to {OUT_DIR}")


if __name__ == "__main__":
    main()
