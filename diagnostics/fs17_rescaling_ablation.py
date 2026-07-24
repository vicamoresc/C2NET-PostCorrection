#!/usr/bin/env python3
"""
Replaces the degenerate orig-only rescaling ablation: the previous version of
the manuscript reported three identical rows because Huber regression with a
StandardScaler is linear-invariant on the orig (raw processor) features. This
is uninformative.

The ablation that does carry information is the same comparison on the full
17-feature pool (FS17), because the curvature, interaction and ratio features
are non-linear in the inputs: P_r^2 != P_raw^2, P_i*P_j depends on the scale
of each processor, etc. Rescaling P_raw before constructing these features
changes the numerical conditioning of the engineered columns, and we want to
quantify whether that materially shifts model accuracy and stability.

Three configurations are compared, all under Huber regression with FS17 as
the candidate pool and repeated 5-fold CV (10 repeats x 5 folds):

    1. Fold-wise rescaling (Eq. 1, computed from training fold) - default
    2. No rescaling: raw C2X and C2XC fed to the same FS17 transformations
    3. Leaky rescaling: Eq. 1 with parameters from the full dataset

We report mean RMSE +- SD plus the best-subset RMSE under exhaustive search
restricted to FS17 with size k = 6 (the original paper's plateau optimum).
"""

from __future__ import annotations

import itertools
import warnings
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
OUT_DIR = SCRIPT_DIR.parent / "output" / "fs17_rescaling_ablation_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
RELATIVE_ERROR_FLOOR = 1.0


def load_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    for c in ["C2RCC", "C2X", "C2XC", "Medicion"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["C2RCC", "C2X", "C2XC", "Medicion"]).reset_index(drop=True)


def rescaling_params(df_sub):
    sigma = df_sub["C2RCC"].std(); mu = df_sub["C2RCC"].mean()
    c2x_s = sigma / df_sub["C2X"].std(); c2x_o = mu - df_sub["C2X"].mean() * c2x_s
    c2xc_s = sigma / df_sub["C2XC"].std(); c2xc_o = mu - df_sub["C2XC"].mean() * c2xc_s
    return c2x_s, c2x_o, c2xc_s, c2xc_o


def build_fs17(df, mode, params=None):
    """Build the 17-feature pool either with rescaling or with raw values."""
    if mode == "no_rescale":
        c2rcc = df["C2RCC"].values.astype(float)
        c2x_r = df["C2X"].values.astype(float)
        c2xc_r = df["C2XC"].values.astype(float)
    else:
        c2x_s, c2x_o, c2xc_s, c2xc_o = params
        c2rcc = df["C2RCC"].values.astype(float)
        c2x_r = df["C2X"].values.astype(float) * c2x_s + c2x_o
        c2xc_r = df["C2XC"].values.astype(float) * c2xc_s + c2xc_o
    stack = np.column_stack([c2rcc, c2x_r, c2xc_r])
    return np.column_stack([
        c2rcc, c2x_r, c2xc_r,
        stack.mean(axis=1), np.median(stack, axis=1),
        c2x_r * c2rcc / 100, c2xc_r * c2rcc / 100, c2x_r * c2xc_r / 100,
        c2rcc ** 2, np.sqrt(np.abs(c2rcc)),
        c2x_r ** 2, np.sqrt(np.abs(c2x_r)),
        c2xc_r ** 2, np.sqrt(np.abs(c2xc_r)),
        c2xc_r / (c2rcc + 1e-5),
        c2x_r / (c2rcc + 1e-5),
        c2x_r / (c2xc_r + 1e-5),
    ])


def repeated_cv_fs17(df, mode):
    """Repeated 5-fold CV with FS17 (all 17 features)."""
    y = df["Medicion"].values
    rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    leak_params = rescaling_params(df) if mode == "leaky_rescale" else None
    rmses = []
    r2s = []
    for tr, te in rkf.split(df):
        if mode == "fold_rescale":
            params = rescaling_params(df.iloc[tr])
        elif mode == "leaky_rescale":
            params = leak_params
        else:
            params = None
        X = build_fs17(df, mode, params)
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        m = HuberRegressor(epsilon=1.35, max_iter=200)
        m.fit(Xtr, y[tr])
        yp = m.predict(Xte)
        rmses.append(np.sqrt(mean_squared_error(y[te], yp)))
        r2s.append(r2_score(y[te], yp))
    arr_rmse = np.array(rmses)
    arr_r2 = np.array(r2s)
    return arr_rmse.mean(), arr_rmse.std(), arr_r2.mean()


def repeated_cv_subset(df, mode, indices):
    """Repeated 5-fold CV with a fixed subset of FS17 columns."""
    y = df["Medicion"].values
    rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    leak_params = rescaling_params(df) if mode == "leaky_rescale" else None
    rmses = []
    for tr, te in rkf.split(df):
        if mode == "fold_rescale":
            params = rescaling_params(df.iloc[tr])
        elif mode == "leaky_rescale":
            params = leak_params
        else:
            params = None
        X = build_fs17(df, mode, params)[:, list(indices)]
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        m = HuberRegressor(epsilon=1.35, max_iter=200)
        m.fit(Xtr, y[tr])
        rmses.append(np.sqrt(mean_squared_error(y[te], m.predict(Xte))))
    arr = np.array(rmses)
    return arr.mean(), arr.std()


def main():
    df = load_data()
    print(f"Loaded {len(df)} samples")

    rows = []
    modes = [
        ("fold_rescale", "Fold-wise rescaling (Eq. 1)"),
        ("no_rescale", "No rescaling (raw C2X, C2XC)"),
        ("leaky_rescale", "Rescaling on full data (leaky)"),
    ]

    print("\nFS17 full pool (17 features):")
    for mode, label in modes:
        mu, sd, r2 = repeated_cv_fs17(df, mode)
        rows.append({"mode": mode, "label": label, "scope": "FS17 (all 17)",
                     "rmse_mean": mu, "rmse_sd": sd, "r2_mean": r2})
        print(f"  {label:45s}  RMSE={mu:6.2f} +- {sd:5.2f}  R2={r2:+.3f}")

    # Now: best k=6 subset under each mode, found by enumeration restricted to k=6.
    # For the no_rescale and leaky_rescale modes, the best subset may differ from
    # the fold_rescale best (since the underlying features differ). We enumerate
    # all C(17,6)=12376 subsets per mode under single-seed 5-fold CV (screening),
    # then re-evaluate the winner under repeated CV.
    from sklearn.model_selection import KFold

    def screen_best_k6(mode):
        y = df["Medicion"].values
        leak_params = rescaling_params(df) if mode == "leaky_rescale" else None
        best_rmse = np.inf
        best = None
        for combo in itertools.combinations(range(17), 6):
            kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
            fold_rmses = []
            for tr, te in kf.split(df):
                if mode == "fold_rescale":
                    params = rescaling_params(df.iloc[tr])
                elif mode == "leaky_rescale":
                    params = leak_params
                else:
                    params = None
                X = build_fs17(df, mode, params)[:, list(combo)]
                sc = StandardScaler()
                Xtr = sc.fit_transform(X[tr])
                Xte = sc.transform(X[te])
                m = HuberRegressor(epsilon=1.35, max_iter=200)
                m.fit(Xtr, y[tr])
                fold_rmses.append(np.sqrt(mean_squared_error(y[te], m.predict(Xte))))
            r = float(np.mean(fold_rmses))
            if r < best_rmse:
                best_rmse = r
                best = combo
        return best

    print("\nBest k=6 subset under each rescaling mode (exhaustive screen):")
    feature_names = [
        "C2RCC", "C2X_r", "C2XC_r",
        "Mean_r", "Median_r",
        "C2X_r_x_C2RCC", "C2XC_r_x_C2RCC", "C2X_r_x_C2XC_r",
        "C2RCC_sq", "sqrt_C2RCC",
        "C2X_r_sq", "sqrt_C2X_r",
        "C2XC_r_sq", "sqrt_C2XC_r",
        "C2XC_r_div_C2RCC", "C2X_r_div_C2RCC", "C2X_r_div_C2XC_r",
    ]
    for mode, label in modes:
        best = screen_best_k6(mode)
        mu, sd = repeated_cv_subset(df, mode, best)
        rows.append({"mode": mode, "label": label, "scope": "FS17 best-k6",
                     "rmse_mean": mu, "rmse_sd": sd, "r2_mean": np.nan,
                     "subset": "+".join(feature_names[i] for i in best)})
        print(f"  {label:45s}  subset={[feature_names[i] for i in best]}")
        print(f"  {'':45s}  RMSE={mu:6.2f} +- {sd:5.2f}")

    pd.DataFrame(rows).to_csv(OUT_DIR / "fs17_rescaling_ablation.csv", index=False)
    print(f"\nWritten {OUT_DIR}/fs17_rescaling_ablation.csv")


if __name__ == "__main__":
    main()
