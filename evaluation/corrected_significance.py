#!/usr/bin/env python3
"""
CV-corrected significance tests for Huber vs RF (and MLP), addressing the
reviewer concern that a Wilcoxon test on per-sample squared errors pooled across
50 repeated-CV folds inflates the effective n (each sample appears ~10 times as
a test point), making p-values anti-conservative.

Three complementary, non-pseudoreplicated tests are reported:

  (A) Wilcoxon on single-5-fold out-of-fold squared errors: each sample appears
      exactly once (n=252 independent observations).
  (B) Wilcoxon on per-sample squared errors first averaged across the repeats of
      repeated CV (one observation per sample, n=252).
  (C) Nadeau-Bengio corrected paired t-test on the 50 per-fold RMSE differences,
      which corrects the variance for the train/test overlap of repeated CV.

Uses the paper's 'orig' 3-feature model with fold-wise rescaling.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, t as student_t
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
SEED = 42
N_SPLITS = 5
N_REPEATS = 10


def load_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    for c in ["C2RCC", "C2X", "C2XC", "Medicion"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=["C2RCC", "C2X", "C2XC", "Medicion"]).reset_index(drop=True)


def rescaling_params(sub):
    sigma = sub["C2RCC"].std(); mu = sub["C2RCC"].mean()
    c2x_s = sigma / sub["C2X"].std(); c2x_o = mu - sub["C2X"].mean() * c2x_s
    c2xc_s = sigma / sub["C2XC"].std(); c2xc_o = mu - sub["C2XC"].mean() * c2xc_s
    return c2x_s, c2x_o, c2xc_s, c2xc_o


def build_orig(df, p):
    c2x_s, c2x_o, c2xc_s, c2xc_o = p
    return np.column_stack([
        df["C2RCC"].values,
        df["C2X"].values * c2x_s + c2x_o,
        df["C2XC"].values * c2xc_s + c2xc_o,
    ])


def models():
    return {
        "Huber": HuberRegressor(epsilon=1.35, max_iter=200),
        "MLP": MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=1000,
                            early_stopping=True, random_state=SEED),
        "RF": RandomForestRegressor(n_estimators=200, max_depth=15, random_state=SEED),
    }


def single_oof_se(df):
    """One squared error per sample from a single 5-fold CV."""
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    y = df["Medicion"].values
    se = {m: np.full(len(df), np.nan) for m in models()}
    for tr, te in kf.split(df):
        p = rescaling_params(df.iloc[tr]); X = build_orig(df, p)
        sc = StandardScaler(); Xtr = sc.fit_transform(X[tr]); Xte = sc.transform(X[te])
        for name, mdl in models().items():
            mdl.fit(Xtr, y[tr])
            se[name][te] = (mdl.predict(Xte) - y[te]) ** 2
    return se


def repeated_cv(df):
    """Per-sample SE averaged across repeats, and per-fold RMSE per model."""
    rkf = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    y = df["Medicion"].values
    se_sum = {m: np.zeros(len(df)) for m in models()}
    se_cnt = np.zeros(len(df))
    fold_rmse = {m: [] for m in models()}
    fold_i = 0
    for tr, te in rkf.split(df):
        p = rescaling_params(df.iloc[tr]); X = build_orig(df, p)
        sc = StandardScaler(); Xtr = sc.fit_transform(X[tr]); Xte = sc.transform(X[te])
        # count each test sample once per repeat; se_cnt tracks appearances
        if fold_i < N_SPLITS:
            pass
        for name, mdl in models().items():
            mdl.fit(Xtr, y[tr])
            e2 = (mdl.predict(Xte) - y[te]) ** 2
            se_sum[name][te] += e2
            fold_rmse[name].append(np.sqrt(e2.mean()))
        se_cnt[te] += 1
        fold_i += 1
    se_mean = {m: se_sum[m] / se_cnt for m in models()}
    fold_rmse = {m: np.array(v) for m, v in fold_rmse.items()}
    return se_mean, fold_rmse


def nadeau_bengio_t(diff, n_train, n_test):
    """Corrected paired t-test for repeated CV (Nadeau & Bengio 2003)."""
    d_mean = diff.mean()
    d_var = diff.var(ddof=1)
    J = len(diff)
    corrected_var = d_var * (1.0 / J + n_test / n_train)
    t_stat = d_mean / np.sqrt(corrected_var)
    p = 2 * student_t.sf(abs(t_stat), df=J - 1)
    return t_stat, p


def main():
    df = load_data()
    n = len(df)
    print(f"Loaded {n} samples\n")

    # (A) single-OOF Wilcoxon
    se = single_oof_se(df)
    print("(A) Wilcoxon on single-5-fold OOF squared errors (n=252, one per sample):")
    for a, b in [("Huber", "MLP"), ("Huber", "RF"), ("MLP", "RF")]:
        stat, p = wilcoxon(se[a], se[b], alternative="two-sided")
        print(f"    {a:5s} vs {b:5s}:  W={stat:9.1f}  p={p:.4f}  {'sig' if p<0.05 else 'ns'}")

    # (B) & (C) repeated CV
    se_mean, fold_rmse = repeated_cv(df)
    print("\n(B) Wilcoxon on per-sample SE averaged across repeats (n=252):")
    for a, b in [("Huber", "MLP"), ("Huber", "RF"), ("MLP", "RF")]:
        stat, p = wilcoxon(se_mean[a], se_mean[b], alternative="two-sided")
        print(f"    {a:5s} vs {b:5s}:  W={stat:9.1f}  p={p:.4f}  {'sig' if p<0.05 else 'ns'}")

    n_test = round(n / N_SPLITS)
    n_train = n - n_test
    print(f"\n(C) Nadeau-Bengio corrected paired t on 50 per-fold RMSE (n_tr={n_train}, n_te={n_test}):")
    for a, b in [("Huber", "MLP"), ("Huber", "RF"), ("MLP", "RF")]:
        diff = fold_rmse[a] - fold_rmse[b]
        tstat, p = nadeau_bengio_t(diff, n_train, n_test)
        print(f"    {a:5s} vs {b:5s}:  mean dRMSE={diff.mean():+6.3f}  t={tstat:+6.2f}  p={p:.4f}  {'sig' if p<0.05 else 'ns'}")

    print("\nPer-model per-fold RMSE (mean +- sd over 50 folds):")
    for m, v in fold_rmse.items():
        print(f"    {m:5s}: {v.mean():.2f} +- {v.std():.2f}")


if __name__ == "__main__":
    main()
