#!/usr/bin/env python3
"""
Build the RMSE-vs-k curve with Random Forest, parallel to the Huber curve
in rmse_vs_k_with_se.py. Addresses the reviewer concern that the parsimony
claim was conditional on Huber's linear inductive bias.

Strategy
--------
For each k = 1..17:
    * Screen candidates with single-seed 5-fold CV
        - k <= 3: full enumeration (833 subsets total)
        - k >= 4: 200 random subsets per k
    * Re-evaluate the best screened subset with repeated 5-fold CV
      (10 repeats x 5 folds = 50 evaluations) to obtain RMSE_mean +- SD.

Uses the main-paper Random Forest configuration: n_estimators=200,
max_depth=15, random_state=42 -- so the curve is directly comparable to
the Huber curve and to the per-reservoir Table 6.

Output: rf_exhaustive_curve_out/rf_rmse_vs_k.csv plus a PDF with the
RF curve overlaid on the Huber curve.
"""

from __future__ import annotations

import itertools
import warnings
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
OUT_DIR = SCRIPT_DIR.parent / "output" / "rf_exhaustive_curve_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
N_RANDOM_PER_K = 200

ALL_FEATURE_NAMES = [
    "C2RCC", "C2X_r", "C2XC_r",
    "Mean_r", "Median_r",
    "C2X_r_x_C2RCC", "C2XC_r_x_C2RCC", "C2X_r_x_C2XC_r",
    "C2RCC_sq", "sqrt_C2RCC",
    "C2X_r_sq", "sqrt_C2X_r",
    "C2XC_r_sq", "sqrt_C2XC_r",
    "C2XC_r_div_C2RCC", "C2X_r_div_C2RCC", "C2X_r_div_C2XC_r",
]
N = len(ALL_FEATURE_NAMES)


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


def build_all_features(df, p):
    c2x_s, c2x_o, c2xc_s, c2xc_o = p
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


def fresh_rf():
    return RandomForestRegressor(n_estimators=200, max_depth=15, random_state=SEED, n_jobs=1)


def single_seed_cv(df, indices):
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    y = df["Medicion"].values
    rmses = []
    for tr, te in kf.split(df):
        p = rescaling_params(df.iloc[tr])
        X = build_all_features(df, p)[:, list(indices)]
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        m = fresh_rf()
        m.fit(Xtr, y[tr])
        rmses.append(np.sqrt(mean_squared_error(y[te], m.predict(Xte))))
    return float(np.mean(rmses))


def repeated_cv_subset(df, indices, n_repeats=10):
    rkf = RepeatedKFold(n_splits=5, n_repeats=n_repeats, random_state=SEED)
    y = df["Medicion"].values
    rmses = []
    for tr, te in rkf.split(df):
        p = rescaling_params(df.iloc[tr])
        X = build_all_features(df, p)[:, list(indices)]
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        m = fresh_rf()
        m.fit(Xtr, y[tr])
        rmses.append(np.sqrt(mean_squared_error(y[te], m.predict(Xte))))
    arr = np.array(rmses)
    return float(arr.mean()), float(arr.std())


def find_best_subset(df, k, rng):
    n_combos = comb(N, k)
    if k <= 3 or n_combos <= N_RANDOM_PER_K:
        candidates = [tuple(c) for c in itertools.combinations(range(N), k)]
        explored = n_combos
    else:
        candidates = []
        seen = set()
        while len(candidates) < N_RANDOM_PER_K:
            s = tuple(sorted(rng.choice(N, size=k, replace=False).tolist()))
            if s not in seen:
                seen.add(s)
                candidates.append(s)
        explored = N_RANDOM_PER_K
    best_rmse = np.inf
    best = None
    for s in candidates:
        r = single_seed_cv(df, s)
        if r < best_rmse:
            best_rmse = r
            best = s
    return best, explored


def main():
    df = load_data()
    print(f"Loaded {len(df)} samples")
    print(f"RF config: n_estimators=200, max_depth=15 (main-paper config)")
    rng = np.random.default_rng(SEED)
    rows = []
    import time as _t
    t0 = _t.perf_counter()
    for k in range(1, N + 1):
        n_combos = comb(N, k)
        print(f"\nk={k} (C(17,{k})={n_combos})")
        t_k = _t.perf_counter()
        best, explored = find_best_subset(df, k, rng)
        screen_time = _t.perf_counter() - t_k
        rmse_mean, rmse_sd = repeated_cv_subset(df, best)
        eval_time = _t.perf_counter() - t_k - screen_time
        elapsed_total = _t.perf_counter() - t0
        rows.append({
            "k": k,
            "subset": "+".join(ALL_FEATURE_NAMES[i] for i in best),
            "indices": list(best),
            "rmse_mean": rmse_mean,
            "rmse_sd": rmse_sd,
            "n_explored": explored,
            "screen_time_s": screen_time,
            "eval_time_s": eval_time,
        })
        print(f"  best: {[ALL_FEATURE_NAMES[i] for i in best]}")
        print(f"  RMSE (repeated CV): {rmse_mean:.3f} +- {rmse_sd:.3f}")
        print(f"  screened {explored} subsets in {screen_time:.1f}s; "
              f"elapsed total {elapsed_total/60:.1f} min")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "rf_rmse_vs_k.csv", index=False)

    # Plot RF curve overlaid on Huber curve if it exists
    huber_csv = SCRIPT_DIR.parent / "output" / "rmse_vs_k_se_out" / "rmse_vs_k_se.csv"
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ks = df_out["k"].values
    mu = df_out["rmse_mean"].values
    sd = df_out["rmse_sd"].values
    ax.plot(ks, mu, marker="s", color="#d62728", label="Random Forest (200,15)")
    ax.fill_between(ks, mu - sd, mu + sd, color="#d62728", alpha=0.15)
    if huber_csv.exists():
        hdf = pd.read_csv(huber_csv)
        ax.plot(hdf["k"], hdf["rmse_mean"], marker="o", color="#1f77b4", label="Huber")
        ax.fill_between(hdf["k"], hdf["rmse_mean"] - hdf["rmse_sd"],
                        hdf["rmse_mean"] + hdf["rmse_sd"],
                        color="#1f77b4", alpha=0.12)
    ax.axhline(21.24, color="black", ls="--", lw=1.0, label="C2RCC baseline")
    ax.set_xlabel("Number of features ($k$)")
    ax.set_ylabel(r"Repeated 5-fold CV RMSE [$\mu$g/L]")
    ax.set_title("RMSE vs.\\ subset size: Huber vs.\\ Random Forest")
    ax.set_xticks(ks)
    ax.set_xlim(0.5, 17.5)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rmse_vs_k_huber_rf.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "rmse_vs_k_huber_rf.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"\nFigure: {OUT_DIR}/rmse_vs_k_huber_rf.pdf")


if __name__ == "__main__":
    main()
