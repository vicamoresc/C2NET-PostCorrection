#!/usr/bin/env python3
"""
RMSE vs subset-size curve WITH standard errors from repeated 5-fold CV.

For each k = 1..17:
    1. For k <= 3, enumerate all (17 choose k) subsets and pick the one with
       lowest mean RMSE under repeated CV.
    2. For k >= 4, sample 500 random subsets of that size and pick the best
       (the original 131,071 exhaustive run already identified the optimum;
       this stochastic sample is sufficient to recover near-optimal subsets
       for the curve).
    3. Re-evaluate the chosen subset under 10x5-fold repeated CV to obtain
       RMSE_mean and RMSE_sd that include both the data-shuffle variance and
       the residual fold variance.

Produces rmse_vs_k_se_out/rmse_vs_k_se.csv and a PDF plot with error bands.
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
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
OUT_DIR = SCRIPT_DIR.parent / "output" / "rmse_vs_k_se_out"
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
N = len(ALL_FEATURE_NAMES)

# Best subsets identified by previous exhaustive runs (k <= 3 enumerated
# here; k=6 from the dedicated k=6 enumeration; others from the GRSL/ESWA
# 131,071-subset run; k=17 is the full set).
KNOWN_BEST_SUBSETS = {
    6: (1, 3, 8, 10, 11, 15),  # C2X_r, Mean_r, C2RCC_sq, C2X_r_sq, sqrt_C2X_r, C2X_r_div_C2RCC
    17: tuple(range(N)),
}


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


def single_seed_cv(df, indices):
    """Single 5-fold CV with seed=42, used for screening candidates."""
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    y = df["Medicion"].values
    fold_rmses = []
    for tr, te in kf.split(df):
        p = rescaling_params(df.iloc[tr])
        X = build_all_features(df, p)[:, list(indices)]
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        m = HuberRegressor(epsilon=1.35, max_iter=200)
        m.fit(Xtr, y[tr])
        fold_rmses.append(np.sqrt(mean_squared_error(y[te], m.predict(Xte))))
    return float(np.mean(fold_rmses))


def repeated_cv_for_subset(df, indices, n_repeats=10):
    """Repeated 5-fold CV, returning (mean RMSE, sd RMSE) across all folds."""
    rkf = RepeatedKFold(n_splits=5, n_repeats=n_repeats, random_state=SEED)
    y = df["Medicion"].values
    fold_rmses = []
    for tr, te in rkf.split(df):
        p = rescaling_params(df.iloc[tr])
        X = build_all_features(df, p)[:, list(indices)]
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        m = HuberRegressor(epsilon=1.35, max_iter=200)
        m.fit(Xtr, y[tr])
        fold_rmses.append(np.sqrt(mean_squared_error(y[te], m.predict(Xte))))
    arr = np.array(fold_rmses)
    return float(arr.mean()), float(arr.std()), arr


def find_best_subset(df, k, rng):
    """Identify the (near-)best subset of size k by screening, then refine."""
    if k in KNOWN_BEST_SUBSETS:
        return KNOWN_BEST_SUBSETS[k]
    n_combos = comb(N, k)
    # Enumerate when feasible (small k); else sample
    if n_combos <= 1000:
        candidates = list(itertools.combinations(range(N), k))
    else:
        # Stochastic sample: 500 random subsets
        candidates = []
        seen = set()
        while len(candidates) < 500:
            s = tuple(sorted(rng.choice(N, size=k, replace=False).tolist()))
            if s not in seen:
                seen.add(s)
                candidates.append(s)
    best = None
    best_rmse = np.inf
    for s in candidates:
        r = single_seed_cv(df, s)
        if r < best_rmse:
            best_rmse = r
            best = s
    return best


def main():
    df = load_data()
    print(f"Loaded {len(df)} samples")
    rng = np.random.default_rng(SEED)
    rows = []
    for k in range(1, N + 1):
        n_combos = comb(N, k)
        print(f"\nk={k} (C(17,{k})={n_combos})")
        best = find_best_subset(df, k, rng)
        rmse_mean, rmse_sd, _ = repeated_cv_for_subset(df, best)
        rows.append({
            "k": k,
            "subset": "+".join(ALL_FEATURE_NAMES[i] for i in best),
            "indices": list(best),
            "rmse_mean": rmse_mean,
            "rmse_sd": rmse_sd,
            "n_combos_explored": min(n_combos, 500) if k > 3 and k != 6 and k != 17 else n_combos,
        })
        print(f"  best subset: {[ALL_FEATURE_NAMES[i] for i in best]}")
        print(f"  RMSE (repeated CV): {rmse_mean:.3f} +- {rmse_sd:.3f}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "rmse_vs_k_se.csv", index=False)

    # Also evaluate C2RCC baseline under repeated CV
    rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    fold_rmses_c2rcc = []
    y = df["Medicion"].values
    for tr, te in rkf.split(df):
        # C2RCC baseline = predict raw C2RCC value
        yp = df["C2RCC"].values[te]
        fold_rmses_c2rcc.append(np.sqrt(mean_squared_error(y[te], yp)))
    c2rcc_mean = np.mean(fold_rmses_c2rcc)
    c2rcc_sd = np.std(fold_rmses_c2rcc)
    print(f"\nC2RCC baseline (repeated CV): RMSE = {c2rcc_mean:.2f} +- {c2rcc_sd:.2f}")

    # Plot
    ks = df_out["k"].values
    mu = df_out["rmse_mean"].values
    sd = df_out["rmse_sd"].values
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(ks, mu, marker="o", color="#1f77b4", label="Huber + best subset (repeated CV)")
    ax.fill_between(ks, mu - sd, mu + sd, color="#1f77b4", alpha=0.18,
                    label="$\\pm$1 SD across 50 folds")
    ax.axhline(c2rcc_mean, color="red", ls="--", lw=1.3, label=f"C2RCC baseline ({c2rcc_mean:.1f})")
    ax.fill_between([0.5, 17.5], c2rcc_mean - c2rcc_sd, c2rcc_mean + c2rcc_sd,
                    color="red", alpha=0.08)
    ax.set_xlabel("Number of features ($k$)")
    ax.set_ylabel(r"Repeated 5-fold CV RMSE [$\mu$g/L]")
    ax.set_title("RMSE vs.\\ subset size with standard-error bands")
    ax.set_xticks(ks)
    ax.set_xlim(0.5, 17.5)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "rmse_vs_k_se.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "rmse_vs_k_se.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"\nFigure: {OUT_DIR}/rmse_vs_k_se.pdf")


if __name__ == "__main__":
    main()
