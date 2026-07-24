#!/usr/bin/env python3
"""
Stability selection over the symmetric 17-feature pool (FS17), addressing the
reviewer concern that reporting the single lowest-RMSE subset from 131,071
candidates is selection-on-the-statistic ("winner's curse").

Procedure (Meinshausen-Buhlmann adapted to fixed subset size):
    - Draw B subsamples of 80% of the pairs, without replacement.
    - On each subsample, select the best feature subset at fixed small k with
      Huber regression scored by inner 5-fold CV RMSE:
          k=3  -> exhaustive over C(17,3)=680 subsets
          k=6  -> forward sequential selection (greedy), as in the paper's SFS
    - Record the selection frequency pi_j = fraction of subsamples in which
      feature j appears in the selected best-k set.

Rescaling (Eq. 1) is computed once per subsample (consistent across the equal-
sized candidates being ranked, so the ranking is fair); standardisation is fit
on each inner training fold. Features with high pi_j form the robust core;
features selected near chance are interchangeable within the plateau.

Output:
    stability_selection_out/stability_frequencies.csv   pi_j for k=3 and k=6
"""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
OUT_DIR = SCRIPT_DIR.parent / "output" / "stability_selection_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
B = 500                 # number of subsamples
SUBSAMPLE_FRAC = 0.80
INNER_SPLITS = 5

FEATURE_NAMES = [
    "C2RCC", "C2X_r", "C2XC_r",              # orig (3)
    "Mean_r", "Median_r",                    # stats (2)
    "C2X_r_x_C2RCC", "C2XC_r_x_C2RCC", "C2X_r_x_C2XC_r",  # inter (3)
    "C2RCC_sq", "sqrt_C2RCC",                # curv C2RCC
    "C2X_r_sq", "sqrt_C2X_r",                # curv C2X
    "C2XC_r_sq", "sqrt_C2XC_r",              # curv C2XC
    "C2XC_r_div_C2RCC", "C2X_r_div_C2RCC", "C2X_r_div_C2XC_r",  # ratio (3)
]
N_FEAT = len(FEATURE_NAMES)
assert N_FEAT == 17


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


def build_fs17(df, params):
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


def cv_rmse(X, y, cols, kf):
    """Inner 5-fold CV RMSE for the given feature columns."""
    Xs = X[:, list(cols)]
    errs = []
    for tr, te in kf.split(Xs):
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xs[tr]); Xte = sc.transform(Xs[te])
        m = HuberRegressor(epsilon=1.35, max_iter=200).fit(Xtr, y[tr])
        errs.append(np.mean((m.predict(Xte) - y[te]) ** 2))
    return float(np.sqrt(np.mean(errs)))


def best_exhaustive_k(X, y, k, kf):
    best, best_rmse = None, np.inf
    for combo in itertools.combinations(range(N_FEAT), k):
        r = cv_rmse(X, y, combo, kf)
        if r < best_rmse:
            best_rmse, best = r, combo
    return set(best)


def best_forward_k(X, y, k, kf):
    selected = []
    remaining = set(range(N_FEAT))
    while len(selected) < k:
        best_f, best_rmse = None, np.inf
        for f in remaining:
            r = cv_rmse(X, y, selected + [f], kf)
            if r < best_rmse:
                best_rmse, best_f = r, f
        selected.append(best_f); remaining.discard(best_f)
    return set(selected)


def main():
    df = load_data()
    print(f"Loaded {len(df)} samples; B={B} subsamples of {int(SUBSAMPLE_FRAC*100)}%")
    rng = np.random.default_rng(SEED)
    n = len(df)
    m = int(round(SUBSAMPLE_FRAC * n))
    kf = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED)

    counts = {3: np.zeros(N_FEAT), 6: np.zeros(N_FEAT)}
    for b in range(B):
        idx = rng.choice(n, size=m, replace=False)
        sub = df.iloc[idx].reset_index(drop=True)
        params = rescaling_params(sub)
        X = build_fs17(sub, params)
        y = sub["Medicion"].values.astype(float)
        for f in best_exhaustive_k(X, y, 3, kf):
            counts[3][f] += 1
        for f in best_forward_k(X, y, 6, kf):
            counts[6][f] += 1
        if (b + 1) % 50 == 0:
            print(f"  {b+1}/{B} subsamples done")

    rows = []
    for j, name in enumerate(FEATURE_NAMES):
        rows.append({
            "feature": name,
            "pi_k3": counts[3][j] / B,
            "pi_k6": counts[6][j] / B,
        })
    out = pd.DataFrame(rows).sort_values("pi_k3", ascending=False).reset_index(drop=True)
    out.to_csv(OUT_DIR / "stability_frequencies.csv", index=False)

    print("\nStability selection frequencies (sorted by pi at k=3):")
    print(f"  {'feature':<20} {'pi_k3':>7} {'pi_k6':>7}")
    for _, r in out.iterrows():
        print(f"  {r['feature']:<20} {r['pi_k3']:7.3f} {r['pi_k6']:7.3f}")
    print(f"\nWritten to {OUT_DIR}/stability_frequencies.csv")


if __name__ == "__main__":
    main()
