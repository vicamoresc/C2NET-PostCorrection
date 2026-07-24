#!/usr/bin/env python3
"""Stability-selection frequency bar chart (replaces Fig. feature_importance
panel A). pi_j at k=3 and k=6 across B=500 subsamples of 80% of the pairs."""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
CSV = SCRIPT_DIR.parent / "output" / "stability_selection_out" / "stability_frequencies.csv"
FIG_DIR = SCRIPT_DIR.parent / "figures"

LABELS = {
    "sqrt_C2XC_r": r"$\sqrt{|\mathrm{C2XC}_r|}$", "C2XC_r": r"$\mathrm{C2XC}_r$",
    "C2RCC_sq": r"$\mathrm{C2RCC}^2$", "C2X_r_x_C2RCC": r"$\mathrm{C2X}_r\!\cdot\!\mathrm{C2RCC}$",
    "C2XC_r_x_C2RCC": r"$\mathrm{C2XC}_r\!\cdot\!\mathrm{C2RCC}$", "C2RCC": r"$\mathrm{C2RCC}$",
    "C2X_r_x_C2XC_r": r"$\mathrm{C2X}_r\!\cdot\!\mathrm{C2XC}_r$", "Mean_r": r"$\mathrm{Mean}_r$",
    "Median_r": r"$\mathrm{Median}_r$", "sqrt_C2RCC": r"$\sqrt{|\mathrm{C2RCC}|}$",
    "sqrt_C2X_r": r"$\sqrt{|\mathrm{C2X}_r|}$", "C2X_r_sq": r"$\mathrm{C2X}_r^2$",
    "C2XC_r_sq": r"$\mathrm{C2XC}_r^2$", "C2X_r_div_C2XC_r": r"$\mathrm{C2X}_r/\mathrm{C2XC}_r$",
    "C2X_r": r"$\mathrm{C2X}_r$", "C2X_r_div_C2RCC": r"$\mathrm{C2X}_r/\mathrm{C2RCC}$",
    "C2XC_r_div_C2RCC": r"$\mathrm{C2XC}_r/\mathrm{C2RCC}$",
}

d = pd.read_csv(CSV).sort_values("pi_k6", ascending=True).reset_index(drop=True)
y = np.arange(len(d))
fig, ax = plt.subplots(figsize=(7.2, 6))
ax.barh(y - 0.2, d["pi_k3"], height=0.38, label=r"$k=3$ (exhaustive)", color="#4c72b0")
ax.barh(y + 0.2, d["pi_k6"], height=0.38, label=r"$k=6$ (forward)", color="#dd8452")
ax.set_yticks(y); ax.set_yticklabels([LABELS.get(f, f) for f in d["feature"]], fontsize=9)
ax.axvline(0.6, color="grey", ls=":", lw=1)
ax.set_xlabel(r"Selection frequency $\pi_j$ across 500 subsamples")
ax.set_xlim(0, 1); ax.legend(loc="lower right", fontsize=9)
fig.tight_layout()
out = FIG_DIR / "stability_selection.pdf"
fig.savefig(out, bbox_inches="tight")
print("Saved", out)
