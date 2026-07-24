"""
fig_processor_comparison.py
Publication-quality scatter comparing C2RCC, C2X and C2XC processor Chl-a
estimates against in-situ measurements, per reservoir.

Axis policy: the x-axis is scaled to the *in-situ* range and the y-axis to the
*processor-estimate* range, decoupled. The previous square (x=y) limits were
driven by the largest C2XC over-estimate, which squashed every panel's in-situ
axis into a fraction of its width. Per-panel overrides below come from visual
review of the rendered figure.
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR.parent / "data" / "resultados_todos.csv"
OUT_FIG = SCRIPT_DIR.parent / "figures" / "processor_comparison.pdf"

RESERVOIRS = ["Alange", "Orellana", "Tentudía", "Villar del Rey", "Zújar"]

# Per-panel axis overrides: (x_max, y_max). None -> derive from the data
# (in-situ max for x, processor max for y), each with 8% headroom.
AXIS_OVERRIDES = {
    "Alange":         (20,   None),
    "Orellana":       (20,   None),
    "Tentudía":       (200,  None),
    "Villar del Rey": (200,  None),
    "Zújar":          (None, 75),
    "All reservoirs": (200,  None),
}

# ── Load ───────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
df.columns = df.columns.str.strip()
for col in ("Medicion", "C2RCC", "C2X", "C2XC"):
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["Medicion", "C2RCC", "C2X", "C2XC"]).reset_index(drop=True)

subsets = [(r, df[df["Embalse"] == r]) for r in RESERVOIRS]
subsets.append(("All reservoirs", df))


def rmse(obs, pred):
    m = np.isfinite(obs) & np.isfinite(pred)
    return np.sqrt(np.mean((obs[m] - pred[m]) ** 2)) if m.sum() else np.nan


PROC_STYLE = {
    "C2RCC": dict(color="#0077BB", marker="o", label="C2RCC"),
    "C2X":   dict(color="#EE7733", marker="^", label="C2X"),
    "C2XC":  dict(color="#009988", marker="s", label="C2XC"),
}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 9,
    "axes.titlesize": 9, "legend.fontsize": 7.5, "figure.dpi": 300,
})

fig, axes = plt.subplots(2, 3, figsize=(6.7, 4.5), constrained_layout=True)
axes = axes.flatten()

for idx, (title, sub) in enumerate(subsets):
    ax = axes[idx]
    obs_all = sub["Medicion"].values.astype(float)
    proc_all = np.concatenate([sub[p].values.astype(float) for p in PROC_STYLE])

    x_over, y_over = AXIS_OVERRIDES.get(title, (None, None))
    # 2% pad beyond an explicit limit so a point sitting exactly on it is not clipped
    x_hi = x_over * 1.02 if x_over else np.nanmax(obs_all) * 1.08
    y_hi = y_over * 1.02 if y_over else np.nanmax(proc_all) * 1.08

    ax.set_xlim(0, x_hi)
    ax.set_ylim(0, y_hi)

    # No 1:1 line here: with x and y scaled independently it would not sit at 45
    # degrees, and a "parity" line that is not diagonal misleads more than it helps.
    # The bias direction is already legible from the axis ranges themselves.

    rmse_texts = []
    for proc, style in PROC_STYLE.items():
        pred = sub[proc].values.astype(float)
        ax.scatter(obs_all, pred, c=style["color"], marker=style["marker"],
                   s=22, alpha=0.75, edgecolors="none", label=style["label"], zorder=3)
        rmse_texts.append(f"{proc}: {rmse(obs_all, pred):.1f}")

    # RMSE box: top-right, so it clears the low-x point cloud
    ax.text(0.96, 0.96, "RMSE (µg/l)\n" + "\n".join(rmse_texts),
            transform=ax.transAxes, fontsize=6.5, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", alpha=0.85))

    ax.set_title(f"{title}  (n = {len(sub)})")
    ax.grid(True, alpha=0.3)
    if idx >= 3:
        ax.set_xlabel("In-situ Chl-a (µg/l)")
    if idx % 3 == 0:
        ax.set_ylabel("Processor estimate (µg/l)")

legend_handles = [
    Line2D([0], [0], marker=s["marker"], color="w", markerfacecolor=s["color"],
           markersize=6, label=s["label"]) for s in PROC_STYLE.values()
]
# legend sits centre-right: the low-y points near in-situ 200 occupy lower-right
axes[-1].legend(handles=legend_handles, loc="center right", framealpha=0.9)

OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(str(OUT_FIG), bbox_inches="tight")
plt.close(fig)
print(f"Figure saved to {OUT_FIG}")
