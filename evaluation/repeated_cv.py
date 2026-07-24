#!/usr/bin/env python3
"""
Repeated 5-fold cross-validation (10 repeats) on the pooled dataset and per
reservoir, addressing the reviewer concern that single-seed splits give
unreliable point estimates.

Outputs:
    repeated_cv_out/repeated_cv_pooled.csv      Huber/MLP/RF on pooled data
    repeated_cv_out/repeated_cv_per_reservoir.csv  Same, per reservoir

Each row reports RMSE_mean, RMSE_sd, R2_mean, R2_sd, MdAPE_mean, MdAPE_sd,
n_test, computed over (n_repeats * n_splits) = 50 fold evaluations.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
OUT_DIR = SCRIPT_DIR.parent / "output" / "repeated_cv_out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 10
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


def build_orig(df_sub, p):
    c2x_s, c2x_o, c2xc_s, c2xc_o = p
    return np.column_stack([
        df_sub["C2RCC"].values,
        df_sub["C2X"].values * c2x_s + c2x_o,
        df_sub["C2XC"].values * c2xc_s + c2xc_o,
    ])


def fresh_models():
    return {
        "Huber": HuberRegressor(epsilon=1.35, max_iter=200),
        "MLP": MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=1000,
                            early_stopping=True, random_state=SEED),
        "RF": RandomForestRegressor(n_estimators=200, max_depth=15, random_state=SEED),
    }


def metrics(y, yp):
    res = yp - y
    rmse = float(np.sqrt(np.mean(res ** 2)))
    r2 = float(r2_score(y, yp))
    denom = np.maximum(np.abs(y), RELATIVE_ERROR_FLOOR)
    mdape = float(np.median(np.abs(res) / denom) * 100)
    mbe = float(np.mean(res))
    return rmse, r2, mdape, mbe


def run_repeated(df, label):
    rows = []
    y = df["Medicion"].values
    if len(df) < 10:
        return rows  # too small for repeated CV
    rkf = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    fold_metrics = {m: [] for m in fresh_models()}
    for tr, te in rkf.split(df):
        p = rescaling_params(df.iloc[tr])
        X = build_orig(df, p)
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        for mname, model in fresh_models().items():
            model.fit(Xtr, y[tr])
            yp = model.predict(Xte)
            fold_metrics[mname].append(metrics(y[te], yp))
    for mname, mlist in fold_metrics.items():
        arr = np.array(mlist)
        rows.append({
            "scope": label,
            "model": mname,
            "n_test_per_fold": int(np.round(len(df) / N_SPLITS)),
            "rmse_mean": arr[:, 0].mean(),
            "rmse_sd": arr[:, 0].std(),
            "r2_mean": arr[:, 1].mean(),
            "r2_sd": arr[:, 1].std(),
            "mdape_mean": arr[:, 2].mean(),
            "mdape_sd": arr[:, 2].std(),
            "mbe_mean": arr[:, 3].mean(),
            "mbe_sd": arr[:, 3].std(),
        })
    return rows


def main():
    df = load_data()
    print(f"Loaded {len(df)} samples")

    # Pooled
    print("Pooled repeated CV ...")
    rows_pool = run_repeated(df, "All")

    # Per-reservoir
    print("Per-reservoir repeated CV ...")
    rows_res = []
    for res in sorted(df["Embalse"].unique()):
        sub = df[df["Embalse"] == res].reset_index(drop=True)
        print(f"  {res} (n={len(sub)})")
        rows_res.extend(run_repeated(sub, res))

    pd.DataFrame(rows_pool).to_csv(OUT_DIR / "repeated_cv_pooled.csv", index=False)
    pd.DataFrame(rows_res).to_csv(OUT_DIR / "repeated_cv_per_reservoir.csv", index=False)
    print(f"\nWritten to {OUT_DIR}/")

    # Pretty print
    print("\nPooled:")
    for r in rows_pool:
        print(f"  {r['model']:6s}  RMSE={r['rmse_mean']:6.2f}+-{r['rmse_sd']:4.2f}  "
              f"R2={r['r2_mean']:+.3f}+-{r['r2_sd']:.3f}  "
              f"MdAPE={r['mdape_mean']:5.1f}+-{r['mdape_sd']:4.1f}%")
    print("\nPer reservoir (Huber only):")
    for r in rows_res:
        if r["model"] != "Huber":
            continue
        print(f"  {r['scope']:18s} Huber  RMSE={r['rmse_mean']:6.2f}+-{r['rmse_sd']:4.2f}  "
              f"MdAPE={r['mdape_mean']:5.1f}+-{r['mdape_sd']:4.1f}%")


if __name__ == "__main__":
    main()
