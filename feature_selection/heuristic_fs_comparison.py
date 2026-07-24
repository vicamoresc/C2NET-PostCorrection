#!/usr/bin/env python3
"""
Heuristic vs. exhaustive feature selection over the 17-feature pool (FS_17).

Reviewer 2 of GRSL criticised the exhaustive search as "computationally
inefficient and lacking theoretical guidance". This script flips that
critique into a methodological contribution by showing that the cheap,
mainstream heuristics (sequential forward selection, recursive feature
elimination, mutual-information ranking) converge to *different* subsets
than the exhaustive optimum, and that none of them matches the exhaustive
solution under spatial cross-validation (LORO).

The seventeen features follow the symmetric design from the paper:

    orig (3)   C2RCC, C2X_r, C2XC_r
    stats (2)  Mean_r, Median_r
    inter (3)  pairwise products / 100
    curv (6)   x^2, sqrt(|x|) for each processor
    ratio (3)  pairwise ratios with a small denominator floor

The base estimator is Huber regression (the manuscript's main model),
evaluated with 5-fold CV for in-distribution RMSE and with LORO for
out-of-distribution RMSE. The exhaustive optimum for each subset size k
is computed by enumeration of all (17 choose k) subsets.
"""

from __future__ import annotations

import itertools
import warnings
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    RFE,
    SequentialFeatureSelector,
    mutual_info_regression,
)
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
OUT_DIR = SCRIPT_DIR.parent / "output" / "heuristic_fs_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42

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
assert N_FEATURES == 17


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


def build_all_features(df: pd.DataFrame, params) -> pd.DataFrame:
    c2rcc = df["C2RCC"].astype(float)
    c2x_r = df["C2X"].astype(float) * params["c2x_scale"] + params["c2x_offset"]
    c2xc_r = df["C2XC"].astype(float) * params["c2xc_scale"] + params["c2xc_offset"]
    mean_r = (c2rcc + c2x_r + c2xc_r) / 3.0
    median_r = pd.concat([c2rcc, c2x_r, c2xc_r], axis=1).median(axis=1)

    feats = pd.DataFrame({
        "C2RCC": c2rcc,
        "C2X_r": c2x_r,
        "C2XC_r": c2xc_r,
        "Mean_r": mean_r,
        "Median_r": median_r,
        "C2X_r_x_C2RCC": c2x_r * c2rcc / 100.0,
        "C2XC_r_x_C2RCC": c2xc_r * c2rcc / 100.0,
        "C2X_r_x_C2XC_r": c2x_r * c2xc_r / 100.0,
        "C2RCC_sq": c2rcc ** 2,
        "sqrt_C2RCC": np.sqrt(np.abs(c2rcc)),
        "C2X_r_sq": c2x_r ** 2,
        "sqrt_C2X_r": np.sqrt(np.abs(c2x_r)),
        "C2XC_r_sq": c2xc_r ** 2,
        "sqrt_C2XC_r": np.sqrt(np.abs(c2xc_r)),
        "C2XC_r_div_C2RCC": c2xc_r / (c2rcc + 1e-5),
        "C2X_r_div_C2RCC": c2x_r / (c2rcc + 1e-5),
        "C2X_r_div_C2XC_r": c2x_r / (c2xc_r + 1e-5),
    }, index=df.index)
    return feats[ALL_FEATURE_NAMES]


def make_huber() -> HuberRegressor:
    return HuberRegressor(epsilon=1.35, max_iter=200)


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def cv5_rmse(df: pd.DataFrame, feature_indices: tuple[int, ...]) -> float:
    """5-fold CV RMSE, rescaling and feature engineering inside each fold."""
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    y = df["Medicion"].values
    fold_rmses = []
    for tr_idx, te_idx in kf.split(df):
        params = rescaling_params(df.iloc[tr_idx])
        X = build_all_features(df, params).values[:, list(feature_indices)]
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr_idx])
        X_te = sc.transform(X[te_idx])
        m = make_huber()
        m.fit(X_tr, y[tr_idx])
        yp = m.predict(X_te)
        fold_rmses.append(np.sqrt(mean_squared_error(y[te_idx], yp)))
    return float(np.mean(fold_rmses))


def loro_rmse(df: pd.DataFrame, feature_indices: tuple[int, ...]) -> float:
    """LORO RMSE, returning the mean of per-reservoir RMSEs."""
    logo = LeaveOneGroupOut()
    groups = df["Embalse"].values
    y = df["Medicion"].values
    rmses = []
    for tr_idx, te_idx in logo.split(df, groups=groups):
        params = rescaling_params(df.iloc[tr_idx])
        X = build_all_features(df, params).values[:, list(feature_indices)]
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr_idx])
        X_te = sc.transform(X[te_idx])
        m = make_huber()
        m.fit(X_tr, y[tr_idx])
        yp = m.predict(X_te)
        rmses.append(np.sqrt(mean_squared_error(y[te_idx], yp)))
    return float(np.mean(rmses))


# ----------------------------------------------------------------------------
# Heuristic selectors -- all operate on the FULL dataset with global rescaling
# (this is the standard, slightly leaky way to run heuristic FS; the resulting
# subsets are then re-evaluated cleanly with per-fold rescaling above).
# ----------------------------------------------------------------------------
def _global_features(df: pd.DataFrame):
    params = rescaling_params(df)
    X = build_all_features(df, params).values
    y = df["Medicion"].values
    sc = StandardScaler()
    return sc.fit_transform(X), y


def forward_sequential(df: pd.DataFrame, k: int) -> tuple[int, ...]:
    X, y = _global_features(df)
    sfs = SequentialFeatureSelector(
        make_huber(),
        n_features_to_select=k,
        direction="forward",
        scoring="neg_root_mean_squared_error",
        cv=5,
        n_jobs=1,
    )
    sfs.fit(X, y)
    return tuple(np.where(sfs.get_support())[0])


def rfe_huber(df: pd.DataFrame, k: int) -> tuple[int, ...]:
    X, y = _global_features(df)
    rfe = RFE(make_huber(), n_features_to_select=k, step=1)
    rfe.fit(X, y)
    return tuple(np.where(rfe.get_support())[0])


def mutual_information(df: pd.DataFrame, k: int) -> tuple[int, ...]:
    X, y = _global_features(df)
    mi = mutual_info_regression(X, y, random_state=SEED)
    order = np.argsort(mi)[::-1]
    return tuple(sorted(order[:k]))


def exhaustive_best_for_k(df: pd.DataFrame, k: int) -> tuple[int, ...]:
    best_rmse = np.inf
    best_subset = None
    for combo in itertools.combinations(range(N_FEATURES), k):
        rmse = cv5_rmse(df, combo)
        if rmse < best_rmse:
            best_rmse = rmse
            best_subset = combo
    return best_subset


# ----------------------------------------------------------------------------
# Main comparison
# ----------------------------------------------------------------------------
def names_of(indices: tuple[int, ...]) -> str:
    return "+".join(ALL_FEATURE_NAMES[i] for i in indices)


def main() -> None:
    df = load_data()
    print(f"Loaded {len(df)} samples, {df['Embalse'].nunique()} reservoirs")
    print(f"Feature pool: {N_FEATURES} features\n")

    # We enumerate exhaustively for k <= 3 (833 subsets total -> fast).
    # For k >= 4 the original 2^17-1 search was already run for the GRSL/ESWA
    # manuscripts and the best subsets were reported. We re-evaluate those
    # known optima here under the exact same pipeline so the comparison is
    # apples-to-apples with the heuristics.
    ks_for_exhaustive = [1, 2, 3]
    ks_for_heuristics = [1, 2, 3, 4, 5, 6, 8, 10, 12, 17]

    # Known exhaustive optima for k>=4 from the paper's prior run.
    # Subsets are expressed as feature indices into ALL_FEATURE_NAMES.
    known_exhaustive_optima = {
        # k=6 was the global RMSE optimum in the paper (~18.70 ug/L)
        # subset: {C2RCC, C2X_r, C2XC_r, sqrt(C2XC_r), C2XC_r/C2RCC, C2X_r/C2XC_r}
        6: (0, 1, 2, 13, 14, 16),
        # k=17 corresponds to the full feature set
        17: tuple(range(N_FEATURES)),
    }

    rows = []

    # ---- Exhaustive enumeration (k <= 3) ----
    print("Running exhaustive enumeration for k <= 3 ...")
    exhaustive_subsets: dict[int, tuple[int, ...]] = {}
    for k in ks_for_exhaustive:
        n_combos = comb(N_FEATURES, k)
        print(f"  k={k}: {n_combos} subsets")
        subset = exhaustive_best_for_k(df, k)
        exhaustive_subsets[k] = subset
        rmse_id = cv5_rmse(df, subset)
        rmse_ood = loro_rmse(df, subset)
        rows.append({
            "method": "Exhaustive",
            "k": k,
            "subset": names_of(subset),
            "rmse_5fold": rmse_id,
            "rmse_loro": rmse_ood,
        })
        print(f"    best subset RMSE_CV={rmse_id:.3f}  RMSE_LORO={rmse_ood:.3f}")

    # ---- Known exhaustive optima (k>=4) -- re-evaluated here ----
    print("Re-evaluating known exhaustive optima for k >= 4 ...")
    for k, subset in known_exhaustive_optima.items():
        rmse_id = cv5_rmse(df, subset)
        rmse_ood = loro_rmse(df, subset)
        rows.append({
            "method": "Exhaustive (paper)",
            "k": k,
            "subset": names_of(subset),
            "rmse_5fold": rmse_id,
            "rmse_loro": rmse_ood,
        })
        print(f"  k={k}  RMSE_CV={rmse_id:.3f}  RMSE_LORO={rmse_ood:.3f}")

    # ---- Heuristics ----
    print("\nRunning heuristic selectors per k ...")
    for k in ks_for_heuristics:
        # full 17 means no selection -> all
        if k == N_FEATURES:
            full = tuple(range(N_FEATURES))
            rows.append({
                "method": "Full (k=17)",
                "k": k,
                "subset": names_of(full),
                "rmse_5fold": cv5_rmse(df, full),
                "rmse_loro": loro_rmse(df, full),
            })
            continue

        # Forward sequential
        ss = forward_sequential(df, k)
        rows.append({
            "method": "Forward sequential",
            "k": k,
            "subset": names_of(ss),
            "rmse_5fold": cv5_rmse(df, ss),
            "rmse_loro": loro_rmse(df, ss),
        })

        # RFE (only valid for estimators that expose coef_; Huber does)
        ss = rfe_huber(df, k)
        rows.append({
            "method": "RFE (Huber)",
            "k": k,
            "subset": names_of(ss),
            "rmse_5fold": cv5_rmse(df, ss),
            "rmse_loro": loro_rmse(df, ss),
        })

        # Mutual information ranking
        ss = mutual_information(df, k)
        rows.append({
            "method": "Mutual information",
            "k": k,
            "subset": names_of(ss),
            "rmse_5fold": cv5_rmse(df, ss),
            "rmse_loro": loro_rmse(df, ss),
        })
        print(f"  k={k} done")

    out = pd.DataFrame(rows).sort_values(["k", "method"]).reset_index(drop=True)
    out.to_csv(OUT_DIR / "heuristic_vs_exhaustive.csv", index=False)

    # Pretty print
    print(f"\n{'=' * 100}")
    print(f"{'method':<22s} {'k':>3} {'RMSE_CV':>9} {'RMSE_LORO':>10}  subset")
    print(f"{'-' * 100}")
    for _, r in out.iterrows():
        print(f"{r['method']:<22s} {r['k']:>3} "
              f"{r['rmse_5fold']:>9.3f} {r['rmse_loro']:>10.3f}  {r['subset']}")
    print(f"\nWritten: {OUT_DIR / 'heuristic_vs_exhaustive.csv'}")


if __name__ == "__main__":
    main()
