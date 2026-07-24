#!/usr/bin/env python3
"""
In-distribution predicted-vs-observed scatter (P2.4): before/after panels
showing raw C2RCC and the Huber-corrected estimate against in-situ Chl-a, using
single 5-fold out-of-fold predictions (seed 42, orig features, fold-wise
rescaling). Saved as scatter_cv_predicted_vs_observed.pdf to replace the
under-discussed LORO RMSE box-plot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
FIG_DIR = SCRIPT_DIR.parent / "figures"
SEED = 42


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


def oof_huber(df):
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    y = df["Medicion"].values
    pred = np.full(len(df), np.nan)
    for tr, te in kf.split(df):
        p = rescaling_params(df.iloc[tr]); X = build_orig(df, p)
        sc = StandardScaler(); Xtr = sc.fit_transform(X[tr]); Xte = sc.transform(X[te])
        m = HuberRegressor(epsilon=1.35, max_iter=200).fit(Xtr, y[tr])
        pred[te] = m.predict(Xte)
    return pred


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    df = load_data()
    y = df["Medicion"].values
    raw = df["C2RCC"].values
    corr = oof_huber(df)

    reservoirs = sorted(df["Embalse"].unique())
    cmap = plt.get_cmap("tab10")
    colors = {r: cmap(i) for i, r in enumerate(reservoirs)}
    # Axes decoupled: x spans the in-situ range, y the estimate range. A square
    # x=y box wasted ~75% of the vertical space (no estimate exceeds 37 ug/L).
    x_hi = y.max() * 1.05
    y_hi = 50.0

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
    for ax, vals, title in [
        (axes[0], raw, f"Raw C2RCC (RMSE = {rmse(raw, y):.1f} " + r"$\mu$g/L)"),
        (axes[1], corr, f"Huber post-correction (RMSE = {rmse(corr, y):.1f} " + r"$\mu$g/L)"),
    ]:
        for r in reservoirs:
            mask = df["Embalse"].values == r
            ax.scatter(y[mask], vals[mask], s=28, alpha=0.75,
                       color=colors[r], edgecolor="k", linewidth=0.3, label=r)
        # No 1:1 line: with x and y scaled independently it would not be diagonal.
        ax.set_xlim(0, x_hi); ax.set_ylim(0, y_hi)
        ax.set_xlabel(r"In-situ Chl-a ($\mu$g/L)")
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r"Estimated Chl-a ($\mu$g/L)")
    axes[1].legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    out = FIG_DIR / "scatter_cv_predicted_vs_observed.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"raw C2RCC RMSE = {rmse(raw, y):.2f}")
    print(f"Huber OOF  RMSE = {rmse(corr, y):.2f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
