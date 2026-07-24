"""
Generate the 3 remaining Phase 2 figures for the paper:
  M2.1 - Scatter plot predicted vs observed (LORO)
  M2.2 - RMSE boxplot across LORO folds
  M2.4 - Error distribution by trophic state
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
import os

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "resultados_todos.csv")
FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
df.columns = df.columns.str.strip()
for col in ['C2RCC', 'C2X', 'C2XC', 'Medicion']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
mask = df[['C2RCC', 'C2X', 'C2XC', 'Medicion']].notna().all(axis=1)
df = df[mask].copy().reset_index(drop=True)

print("Loaded %d samples" % len(df))
print("Reservoirs:", df['Embalse'].value_counts().to_dict())

# ── Reservoir colors (consistent across all figures) ─────────────────────────
RESERVOIRS = sorted(df['Embalse'].unique())
COLORS = {
    'Alange': '#1f77b4',
    'Orellana': '#ff7f0e',
    'Tentudia': '#2ca02c',      # handle accent variants
    'Tentudía': '#2ca02c',
    'Villar del Rey': '#d62728',
    'Zújar': '#9467bd',
    'Zujar': '#9467bd',
}
# Fallback for any name not in the dict
_fallback_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
for i, r in enumerate(RESERVOIRS):
    if r not in COLORS:
        COLORS[r] = _fallback_colors[i % len(_fallback_colors)]

# ── Helper functions ─────────────────────────────────────────────────────────
def calc_rescaling(df, idx):
    c2x_s = df.loc[idx, 'C2RCC'].std() / df.loc[idx, 'C2X'].std()
    c2x_o = df.loc[idx, 'C2RCC'].mean() - df.loc[idx, 'C2X'].mean() * c2x_s
    c2xc_s = df.loc[idx, 'C2RCC'].std() / df.loc[idx, 'C2XC'].std()
    c2xc_o = df.loc[idx, 'C2RCC'].mean() - df.loc[idx, 'C2XC'].mean() * c2xc_s
    return dict(c2x_scale=c2x_s, c2x_offset=c2x_o, c2xc_scale=c2xc_s, c2xc_offset=c2xc_o)


def make_orig_features(df, params):
    c2x_r = df['C2X'] * params['c2x_scale'] + params['c2x_offset']
    c2xc_r = df['C2XC'] * params['c2xc_scale'] + params['c2xc_offset']
    return pd.DataFrame({'C2RCC': df['C2RCC'], 'C2X_r': c2x_r, 'C2XC_r': c2xc_r}, index=df.index)


def make_model(name):
    if name == 'Huber':
        return HuberRegressor(epsilon=1.35, max_iter=200)
    elif name == 'MLP':
        return MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=1000,
                            early_stopping=True, random_state=42)
    elif name == 'RF':
        return RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)
    else:
        raise ValueError("Unknown model: %s" % name)


def run_loro(df, model_name):
    """Run LORO CV. Returns DataFrame with columns: Embalse, Medicion, predicted."""
    logo = LeaveOneGroupOut()
    groups = df['Embalse'].values
    results = []

    for train_idx, test_idx in logo.split(df, groups=groups):
        # Rescaling params from training fold only
        params = calc_rescaling(df, df.index[train_idx])
        X_train = make_orig_features(df.iloc[train_idx], params)
        X_test = make_orig_features(df.iloc[test_idx], params)
        y_train = df.iloc[train_idx]['Medicion'].values
        y_test = df.iloc[test_idx]['Medicion'].values

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = make_model(model_name)
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)

        for i, ti in enumerate(test_idx):
            results.append({
                'Embalse': df.iloc[ti]['Embalse'],
                'Medicion': y_test[i],
                'predicted': preds[i],
                'C2RCC': df.iloc[ti]['C2RCC'],
                'C2X': df.iloc[ti]['C2X'],
                'C2XC': df.iloc[ti]['C2XC'],
            })

    return pd.DataFrame(results)


def savefig(fig, basename):
    fig.savefig(os.path.join(FIG_DIR, basename + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG_DIR, basename + '.png'), bbox_inches='tight', dpi=300)
    print("  Saved %s.pdf and .png" % basename)


# ── Global plot style ────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 150,
})

# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 1: M2.1 — Scatter plot predicted vs observed (LORO)
# ═════════════════════════════════════════════════════════════════════════════
print("\n--- Figure 1: Scatter LORO predicted vs observed ---")
res_huber = run_loro(df, 'Huber')

reservoirs_sorted = sorted(res_huber['Embalse'].unique())
n_res = len(reservoirs_sorted)

# Layout: 2 rows × 3 columns (last cell empty)
nrows, ncols = 2, 3
fig1, axes_grid = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.2 * nrows))
axes1 = axes_grid.ravel()

# Cap axis at 40 µg/L: predictions never exceed 16 and raw C2RCC never 37, so a
# 100x100 box left ~60% of each panel empty. 11 of 252 points fall outside and
# are reported by the per-panel overflow annotation.
AXIS_CAP = 40
vmin, vmax = 0, AXIS_CAP

for i, emb in enumerate(reservoirs_sorted):
    ax = axes1[i]
    mask = res_huber['Embalse'] == emb
    obs = res_huber.loc[mask, 'Medicion'].values
    pred = res_huber.loc[mask, 'predicted'].values
    c2rcc = res_huber.loc[mask, 'C2RCC'].values

    # C2RCC raw as gray dots
    ax.scatter(obs, c2rcc, c='#bbbbbb', s=30, alpha=0.6, label='C2RCC raw', zorder=2)
    # Model predictions
    ax.scatter(obs, pred, c=COLORS[emb], s=40, alpha=0.8, edgecolors='k',
               linewidths=0.3, label='Huber pred.', zorder=3)

    # 1:1 line
    ax.plot([vmin, vmax], [vmin, vmax], 'k--', lw=0.8, alpha=0.5, zorder=1)

    rmse = np.sqrt(mean_squared_error(obs, pred))
    rmse_c2 = np.sqrt(mean_squared_error(obs, c2rcc))
    n_pts = len(obs)

    # Count points clipped beyond axis limits
    n_clipped = int(np.sum((obs > AXIS_CAP) | (pred > AXIS_CAP) | (c2rcc > AXIS_CAP)))

    # Boxes on the right: the point cloud concentrates at low observed values
    ax.text(0.95, 0.95, 'RMSE=%.2f\nn=%d' % (rmse, n_pts),
            transform=ax.transAxes, va='top', ha='right', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))
    ax.text(0.95, 0.73, 'C2RCC\nRMSE=%.2f' % rmse_c2,
            transform=ax.transAxes, va='top', ha='right', fontsize=9, color='gray',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))

    # Annotate clipped points if any
    if n_clipped > 0:
        ax.text(0.95, 0.05, '%d pts > %d' % (n_clipped, AXIS_CAP),
                transform=ax.transAxes, ha='right', va='bottom', fontsize=8,
                fontstyle='italic', color='#888888')

    ax.set_title(emb, fontweight='bold', fontsize=12)
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_aspect('equal', adjustable='box')
    for coll in ax.collections:
        coll.set_clip_on(True)
    ax.grid(True, alpha=0.3)
    ax.set_ylabel('Predicted Chl-a ($\\mu$g/L)')
    ax.set_xlabel('Observed Chl-a ($\\mu$g/L)')
    # Legend in every panel: the prediction colour changes per reservoir, so a
    # single shared legend would mislabel the other four panels.
    ax.legend(loc='center right', fontsize=8, framealpha=0.9)

# Hide the unused 6th panel
axes1[n_res].set_visible(False)

fig1.suptitle('LORO cross-validation: predicted vs. observed Chl-a', fontsize=14, y=1.01)
fig1.tight_layout()
savefig(fig1, 'scatter_loro_predicted_vs_observed')
plt.close(fig1)

# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 2: M2.2 — RMSE grouped bar chart across LORO folds
# ═════════════════════════════════════════════════════════════════════════════
print("\n--- Figure 2: RMSE bar chart per reservoir ---")
model_names = ['Huber', 'MLP', 'RF']
model_results = {}
for mn in model_names:
    print("  Running LORO for %s..." % mn)
    model_results[mn] = run_loro(df, mn)

# Compute per-reservoir RMSE for each model and baselines
rmse_data = {mn: [] for mn in model_names}
rmse_c2rcc = []
rmse_c2x = []
rmse_c2xc = []

for emb in reservoirs_sorted:
    mask_df = df[df['Embalse'] == emb]
    obs_raw = mask_df['Medicion'].values
    rmse_c2rcc.append(np.sqrt(mean_squared_error(obs_raw, mask_df['C2RCC'].values)))
    rmse_c2x.append(np.sqrt(mean_squared_error(obs_raw, mask_df['C2X'].values)))
    rmse_c2xc.append(np.sqrt(mean_squared_error(obs_raw, mask_df['C2XC'].values)))

    for mn in model_names:
        r = model_results[mn]
        mask = r['Embalse'] == emb
        rmse_data[mn].append(np.sqrt(mean_squared_error(
            r.loc[mask, 'Medicion'].values, r.loc[mask, 'predicted'].values)))

x = np.arange(len(reservoirs_sorted))
n_models = len(model_names)
bar_width = 0.18

fig2, ax2 = plt.subplots(figsize=(9, 4.5))

model_colors = {'Huber': '#1f77b4', 'MLP': '#ff7f0e', 'RF': '#2ca02c'}
for j, mn in enumerate(model_names):
    offset = (j - n_models / 2 + 0.5) * bar_width
    bars = ax2.bar(x + offset, rmse_data[mn], bar_width, label=mn,
                   color=model_colors[mn], edgecolor='white', linewidth=0.5)
    # Value labels on bars
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.05,
                 '%.1f' % b.get_height(), ha='center', va='bottom', fontsize=7)

# Baseline lines
ax2.plot(x, rmse_c2rcc, 's-', color='gray', ms=6, lw=1.5, label='C2RCC (raw)', zorder=5)
ax2.plot(x, rmse_c2x, 'D--', color='#8c564b', ms=5, lw=1.2, label='C2X (raw)', zorder=5)
ax2.plot(x, rmse_c2xc, '^--', color='#e377c2', ms=5, lw=1.2, label='C2XC (raw)', zorder=5)

ax2.set_yscale('log')
ax2.set_ylim(1, 500)
ax2.set_xticks(x)
ax2.set_xticklabels(reservoirs_sorted, fontsize=10)
ax2.set_ylabel('RMSE ($\\mu$g/L)')
ax2.set_title('Per-reservoir RMSE: ML models vs. atmospheric processors (LORO)')
ax2.legend(loc='upper right', fontsize=9, ncol=2)
ax2.grid(axis='y', alpha=0.3, which='both')

# Overall mean RMSE annotation
for mn in model_names:
    overall = np.mean(rmse_data[mn])
    print("  %s overall mean RMSE = %.2f" % (mn, overall))

overall_huber = np.mean(rmse_data['Huber'])
ax2.axhline(overall_huber, ls=':', color='#1f77b4', alpha=0.5, lw=0.8)
ax2.text(len(reservoirs_sorted) - 0.5, overall_huber * 1.08,
         'Huber mean=%.1f' % overall_huber, fontsize=8, color='#1f77b4', ha='right')

fig2.tight_layout()
savefig(fig2, 'rmse_boxplot_loro')
plt.close(fig2)

# ═════════════════════════════════════════════════════════════════════════════
# FIGURE 3: M2.4 — Error distribution by trophic state
# ═════════════════════════════════════════════════════════════════════════════
print("\n--- Figure 3: Error by trophic state ---")

# Use Huber LORO results already computed
res = res_huber.copy()
res['residual'] = res['predicted'] - res['Medicion']
res['rel_error_pct'] = (res['residual'] / res['Medicion']) * 100  # signed relative error (%)

# Trophic classification by sample Medicion value
def trophic_class(val):
    if val < 10:
        return 'Oligotrophic'
    elif val <= 25:
        return 'Mesotrophic'
    elif val <= 75:
        return 'Eutrophic'
    else:
        return 'Hypertrophic'

res['trophic'] = res['Medicion'].apply(trophic_class)

trophic_order = ['Oligotrophic', 'Mesotrophic', 'Eutrophic', 'Hypertrophic']
# Keep only classes that exist
trophic_order = [t for t in trophic_order if t in res['trophic'].values]

print("  Trophic class counts:")
for t in trophic_order:
    n = (res['trophic'] == t).sum()
    med_res = np.median(res.loc[res['trophic'] == t, 'residual'])
    med_rel = np.median(res.loc[res['trophic'] == t, 'rel_error_pct'])
    print("    %s: n=%d, median residual=%.1f, median rel=%.0f%%" % (t, n, med_res, med_rel))

trophic_colors = {
    'Oligotrophic': '#3498db',
    'Mesotrophic': '#2ecc71',
    'Eutrophic': '#f39c12',
    'Hypertrophic': '#e74c3c',
}

fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10, 4.5))

# ── Left panel: signed error (µg/L) ──
data_resid = [res.loc[res['trophic'] == t, 'residual'].values for t in trophic_order]
bp1 = ax3a.boxplot(data_resid, tick_labels=trophic_order, patch_artist=True,
                    widths=0.5, showfliers=True, flierprops=dict(ms=3, alpha=0.5))
for patch, t in zip(bp1['boxes'], trophic_order):
    patch.set_facecolor(trophic_colors[t])
    patch.set_alpha(0.7)

ax3a.axhline(0, ls='--', color='k', lw=0.8, alpha=0.4)
ax3a.set_ylabel('Prediction error ($\\mu$g/L)')
ax3a.set_title('(a) Signed error (predicted $-$ observed)')
ax3a.grid(axis='y', alpha=0.3)

for i, t in enumerate(trophic_order):
    n = (res['trophic'] == t).sum()
    ax3a.text(i + 1, ax3a.get_ylim()[0], 'n=%d' % n, ha='center', va='bottom',
              fontsize=8, fontstyle='italic')

# ── Right panel: relative error (%) — no outliers, capped axis ──
data_rel = [res.loc[res['trophic'] == t, 'rel_error_pct'].values for t in trophic_order]
bp2 = ax3b.boxplot(data_rel, tick_labels=trophic_order, patch_artist=True,
                    widths=0.5, showfliers=False)
for patch, t in zip(bp2['boxes'], trophic_order):
    patch.set_facecolor(trophic_colors[t])
    patch.set_alpha(0.7)

ax3b.axhline(0, ls='--', color='k', lw=0.8, alpha=0.4)
ax3b.set_ylim(-200, 200)
ax3b.set_ylabel('Relative error (%)')
ax3b.set_title('(b) Relative error (predicted $-$ observed) / observed')
ax3b.grid(axis='y', alpha=0.3)

for i, t in enumerate(trophic_order):
    n = (res['trophic'] == t).sum()
    ax3b.text(i + 1, -195, 'n=%d' % n, ha='center', va='bottom',
              fontsize=8, fontstyle='italic')

fig3.suptitle('Prediction error by trophic state (sample-level classification)',
              fontsize=13, y=1.02)
fig3.tight_layout()
savefig(fig3, 'error_by_trophic')
plt.close(fig3)

print("\nAll 3 figures generated successfully.")
