#!/usr/bin/env python3
"""
Statistical significance tests and bootstrapped confidence intervals
for the CV and LORO experiments.

Outputs (for inclusion in the paper):
  1. 95% bootstrapped CIs on RMSE for each model (5-fold CV, pooled)
  2. Wilcoxon signed-rank test on per-sample squared errors between models
  3. 95% bootstrapped CIs on per-reservoir LORO RMSE for Huber

Usage:
    python statistical_tests.py
"""

import pathlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_PATH = pathlib.Path(__file__).resolve().parent.parent / "data" / "resultados_todos.csv"

N_BOOTSTRAP = 2000
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    for col in ['C2RCC', 'C2X', 'C2XC', 'Medicion']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['C2RCC', 'C2X', 'C2XC', 'Medicion']).copy()

    print(f"Loaded {len(df)} samples from reservoirs: {sorted(df['Embalse'].unique())}")
    return df


# ---------------------------------------------------------------------------
# Feature engineering (mirrors the paper's orig group)
# ---------------------------------------------------------------------------
def calc_rescaling(df: pd.DataFrame, idx) -> dict:
    sub = df.loc[idx]
    c2x_s  = sub['C2RCC'].std() / sub['C2X'].std()
    c2x_o  = sub['C2RCC'].mean() - sub['C2X'].mean() * c2x_s
    c2xc_s = sub['C2RCC'].std() / sub['C2XC'].std()
    c2xc_o = sub['C2RCC'].mean() - sub['C2XC'].mean() * c2xc_s
    return dict(c2x_scale=c2x_s, c2x_offset=c2x_o,
                c2xc_scale=c2xc_s, c2xc_offset=c2xc_o)


def make_orig_features(df: pd.DataFrame, params: dict) -> np.ndarray:
    c2x_r  = df['C2X']  * params['c2x_scale']  + params['c2x_offset']
    c2xc_r = df['C2XC'] * params['c2xc_scale'] + params['c2xc_offset']
    return np.column_stack([df['C2RCC'].values, c2x_r.values, c2xc_r.values])


def get_models() -> dict:
    return {
        'Huber': HuberRegressor(epsilon=1.35, max_iter=200),
        'MLP':   MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=1000,
                              random_state=RANDOM_SEED, early_stopping=True),
        'RF':    RandomForestRegressor(n_estimators=200, max_depth=15,
                                       random_state=RANDOM_SEED),
    }


# ---------------------------------------------------------------------------
# 5-fold CV: collect out-of-fold predictions
# ---------------------------------------------------------------------------
def run_cv_oof(df: pd.DataFrame) -> dict:
    """Returns dict model_name -> array of (y_true, y_pred) for all OOF samples."""
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    y = df['Medicion'].values
    oof = {name: np.full((len(df), 2), np.nan) for name in get_models()}

    for tr_idx, te_idx in kf.split(df):
        params = calc_rescaling(df, df.index[tr_idx])
        X_all = make_orig_features(df, params)
        X_tr, X_te = X_all[tr_idx], X_all[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        for name, _ in get_models().items():
            m = get_models()[name]
            m.fit(X_tr_s, y_tr)
            y_pred = m.predict(X_te_s)
            oof[name][te_idx, 0] = y_te
            oof[name][te_idx, 1] = y_pred

    return oof


# ---------------------------------------------------------------------------
# Bootstrap CI on RMSE
# ---------------------------------------------------------------------------
def bootstrap_rmse_ci(y_true: np.ndarray, y_pred: np.ndarray,
                      n_boot: int = N_BOOTSTRAP) -> tuple:
    """Returns (rmse_point, ci_low, ci_high) using percentile bootstrap."""
    n = len(y_true)
    boot_rmses = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_rmses[i] = np.sqrt(np.mean((y_true[idx] - y_pred[idx]) ** 2))
    point = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return point, float(np.percentile(boot_rmses, 2.5)), float(np.percentile(boot_rmses, 97.5))


# ---------------------------------------------------------------------------
# LORO for Huber
# ---------------------------------------------------------------------------
def run_loro_huber(df: pd.DataFrame) -> dict:
    """Returns dict reservoir -> (y_true, y_pred) arrays."""
    logo = LeaveOneGroupOut()
    groups = df['Embalse'].values
    y = df['Medicion'].values
    results = {}

    for tr_idx, te_idx in logo.split(df, groups=groups):
        res_name = df.iloc[te_idx[0]]['Embalse']
        params = calc_rescaling(df, df.index[tr_idx])
        X_all = make_orig_features(df, params)
        X_tr, X_te = X_all[tr_idx], X_all[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        m = HuberRegressor(epsilon=1.35, max_iter=200)
        m.fit(X_tr_s, y_tr)
        y_pred = m.predict(X_te_s)
        results[res_name] = (y_te, y_pred)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = load_data()
    print(f"\nSamples per reservoir:")
    for r, n in df.groupby('Embalse').size().items():
        print(f"  {r}: {n}")

    # ── 1. 5-fold CV: bootstrapped CIs ──────────────────────────────────────
    print(f"\n{'='*70}")
    print("1. BOOTSTRAPPED 95% CIs ON CV RMSE (n_bootstrap={})".format(N_BOOTSTRAP))
    print(f"{'='*70}")

    oof = run_cv_oof(df)
    cv_results = {}
    print(f"\n  {'Model':<10} {'RMSE':>8} {'CI_low':>8} {'CI_high':>8}")
    print(f"  {'-'*40}")
    for name, arr in oof.items():
        y_true, y_pred = arr[:, 0], arr[:, 1]
        rmse, ci_lo, ci_hi = bootstrap_rmse_ci(y_true, y_pred)
        cv_results[name] = (y_true, y_pred, rmse, ci_lo, ci_hi)
        print(f"  {name:<10} {rmse:8.2f} {ci_lo:8.2f} {ci_hi:8.2f}")

    # ── 2. Wilcoxon signed-rank test on squared errors ───────────────────────
    print(f"\n{'='*70}")
    print("2. WILCOXON SIGNED-RANK TEST ON PER-SAMPLE SQUARED ERRORS")
    print(f"{'='*70}")
    print("   H0: median difference in squared errors == 0")

    pairs = [('Huber', 'MLP'), ('Huber', 'RF'), ('MLP', 'RF')]
    print(f"\n  {'Comparison':<20} {'statistic':>12} {'p-value':>12} {'significant?':>14}")
    print(f"  {'-'*62}")
    for m1, m2 in pairs:
        se1 = (cv_results[m1][0] - cv_results[m1][1]) ** 2
        se2 = (cv_results[m2][0] - cv_results[m2][1]) ** 2
        stat, pval = wilcoxon(se1, se2, alternative='two-sided')
        sig = "YES (p<0.05)" if pval < 0.05 else "no"
        print(f"  {m1+' vs '+m2:<20} {stat:12.1f} {pval:12.4f} {sig:>14}")

    # ── 3. LORO Huber: bootstrapped CIs per reservoir ────────────────────────
    print(f"\n{'='*70}")
    print("3. BOOTSTRAPPED 95% CIs ON LORO RMSE (Huber, per reservoir)")
    print(f"{'='*70}")

    loro = run_loro_huber(df)
    print(f"\n  {'Reservoir':<20} {'N':>4} {'RMSE':>8} {'CI_low':>8} {'CI_high':>8}")
    print(f"  {'-'*55}")
    loro_rmses = []
    for res, (y_true, y_pred) in sorted(loro.items()):
        rmse, ci_lo, ci_hi = bootstrap_rmse_ci(y_true, y_pred)
        loro_rmses.append(rmse)
        print(f"  {res:<20} {len(y_true):4d} {rmse:8.2f} {ci_lo:8.2f} {ci_hi:8.2f}")
    print(f"\n  Mean LORO RMSE: {np.mean(loro_rmses):.2f} μg/L")

    print(f"\n{'='*70}")
    print("DONE — copy these values into the paper's Methods/Results sections.")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
