"""
Zújar Bloom Sensitivity Analysis
=================================
Investigates what happens if the 2 extreme bloom events in Zújar
(Medicion ~150 µg/l, Jan 2024) are measurement errors.

Scenarios:
  A – Full dataset (baseline)
  B – Remove bloom samples globally
  C – LORO trained WITHOUT Zújar, tested on Zújar-clean (no blooms)
  D – LORO trained WITHOUT Zújar, tested on full Zújar (with blooms)
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# ── Load data ────────────────────────────────────────────────────────────
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / "data" / "resultados_todos.csv"
df = pd.read_csv(DATA, encoding="utf-8-sig")
df.columns = df.columns.str.strip()
for col in ['C2RCC', 'C2X', 'C2XC', 'Medicion']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
mask = df[['C2RCC', 'C2X', 'C2XC', 'Medicion']].notna().all(axis=1)
df = df[mask].copy().reset_index(drop=True)
print(f"Dataset shape: {df.shape}")
print(f"Reservoirs: {df['Embalse'].unique()}")
print(f"Samples per reservoir:\n{df['Embalse'].value_counts()}\n")

# ── Helper functions ─────────────────────────────────────────────────────

def calc_rescaling(df, idx):
    c2x_s = df.loc[idx, 'C2RCC'].std() / df.loc[idx, 'C2X'].std()
    c2x_o = df.loc[idx, 'C2RCC'].mean() - df.loc[idx, 'C2X'].mean() * c2x_s
    c2xc_s = df.loc[idx, 'C2RCC'].std() / df.loc[idx, 'C2XC'].std()
    c2xc_o = df.loc[idx, 'C2RCC'].mean() - df.loc[idx, 'C2XC'].mean() * c2xc_s
    return dict(c2x_scale=c2x_s, c2x_offset=c2x_o,
                c2xc_scale=c2xc_s, c2xc_offset=c2xc_o)


def make_orig_features(df, params):
    c2x_r  = df['C2X']  * params['c2x_scale']  + params['c2x_offset']
    c2xc_r = df['C2XC'] * params['c2xc_scale'] + params['c2xc_offset']
    return pd.DataFrame({'C2RCC': df['C2RCC'],
                          'C2X_r': c2x_r,
                          'C2XC_r': c2xc_r}, index=df.index)


def make_model():
    return HuberRegressor(epsilon=1.35, max_iter=200)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


# ── 1. Identify bloom samples ───────────────────────────────────────────
print("=" * 70)
print("1. BLOOM SAMPLES (Zujar, Medicion > 100 ug/l)")
print("=" * 70)
# Find Zujar name robustly
zujar_name = [e for e in df['Embalse'].unique() if isinstance(e, str) and 'jar' in e.lower()][0]
print(f"Zujar reservoir name in data: '{zujar_name}'")
bloom_mask = (df['Embalse'] == zujar_name) & (df['Medicion'] > 100)

bloom_idx = df[bloom_mask].index
print(df.loc[bloom_idx])
print(f"\nNumber of bloom samples: {len(bloom_idx)}")

# Identify the Zújar reservoir name used in the data
zujar_name = df.loc[bloom_idx, 'Embalse'].iloc[0] if len(bloom_idx) > 0 else None
print(f"Reservoir name in data: '{zujar_name}'")
zujar_mask = df['Embalse'] == zujar_name
print(f"Total Zújar samples: {zujar_mask.sum()}\n")


# ── 5-fold CV evaluation ────────────────────────────────────────────────

def run_5fold_cv(data, label=""):
    """5-fold CV on given data. Returns overall RMSE, per-reservoir RMSE dict,
    and raw C2RCC RMSE."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    data = data.reset_index(drop=True)

    y_all = data['Medicion'].values
    preds = np.full(len(data), np.nan)

    for train_ix, test_ix in kf.split(data):
        params = calc_rescaling(data, train_ix)
        X_train = make_orig_features(data.iloc[train_ix], params)
        X_test  = make_orig_features(data.iloc[test_ix],  params)
        y_train = data.iloc[train_ix]['Medicion'].values
        y_test  = data.iloc[test_ix]['Medicion'].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_te_s = scaler.transform(X_test)

        model = make_model()
        model.fit(X_tr_s, y_train)
        preds[test_ix] = model.predict(X_te_s)

    overall_rmse = rmse(y_all, preds)
    c2rcc_rmse = rmse(y_all, data['C2RCC'].values)

    # Per-reservoir
    per_res = {}
    for res in data['Embalse'].unique():
        mask = data['Embalse'] == res
        if mask.sum() > 0:
            per_res[res] = {
                'n': int(mask.sum()),
                'huber': rmse(y_all[mask], preds[mask]),
                'c2rcc': rmse(y_all[mask], data.loc[mask, 'C2RCC'].values)
            }

    return overall_rmse, c2rcc_rmse, per_res


# ── LORO evaluation ─────────────────────────────────────────────────────

def run_loro(data, label=""):
    """Leave-One-Reservoir-Out on given data."""
    data = data.reset_index(drop=True)
    reservoirs = data['Embalse'].unique()
    y_all = data['Medicion'].values
    preds = np.full(len(data), np.nan)

    per_res = {}
    for res in reservoirs:
        test_mask = data['Embalse'] == res
        train_mask = ~test_mask
        train_ix = data[train_mask].index
        test_ix  = data[test_mask].index

        params = calc_rescaling(data, train_ix)
        X_train = make_orig_features(data.loc[train_ix], params)
        X_test  = make_orig_features(data.loc[test_ix],  params)
        y_train = data.loc[train_ix, 'Medicion'].values
        y_test  = data.loc[test_ix, 'Medicion'].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_train)
        X_te_s = scaler.transform(X_test)

        model = make_model()
        model.fit(X_tr_s, y_train)
        preds[test_ix] = model.predict(X_te_s)

        per_res[res] = {
            'n': int(test_mask.sum()),
            'huber': rmse(y_test, preds[test_ix]),
            'c2rcc': rmse(y_test, data.loc[test_ix, 'C2RCC'].values)
        }

    overall_rmse = rmse(y_all, preds)
    c2rcc_rmse = rmse(y_all, data['C2RCC'].values)
    return overall_rmse, c2rcc_rmse, per_res


# ── 2. Scenario A — Full dataset (baseline) ─────────────────────────────
print("=" * 70)
print("2. SCENARIO A — Full dataset (baseline), N =", len(df))
print("=" * 70)

a_cv_rmse, a_cv_c2rcc, a_cv_per = run_5fold_cv(df, "A-CV")
print(f"\n5-Fold CV:  Huber RMSE = {a_cv_rmse:.3f}   C2RCC RMSE = {a_cv_c2rcc:.3f}")
print("  Per reservoir:")
for res, v in sorted(a_cv_per.items()):
    print(f"    {res:20s}  n={v['n']:3d}  Huber={v['huber']:.3f}  C2RCC={v['c2rcc']:.3f}")

a_lo_rmse, a_lo_c2rcc, a_lo_per = run_loro(df, "A-LORO")
print(f"\nLORO:       Huber RMSE = {a_lo_rmse:.3f}   C2RCC RMSE = {a_lo_c2rcc:.3f}")
print("  Per reservoir:")
for res, v in sorted(a_lo_per.items()):
    print(f"    {res:20s}  n={v['n']:3d}  Huber={v['huber']:.3f}  C2RCC={v['c2rcc']:.3f}")
print()


# ── 3. Scenario B — Remove blooms globally ──────────────────────────────
df_clean = df.drop(bloom_idx).reset_index(drop=True)
print("=" * 70)
print("3. SCENARIO B — Blooms removed, N =", len(df_clean))
print("=" * 70)

b_cv_rmse, b_cv_c2rcc, b_cv_per = run_5fold_cv(df_clean, "B-CV")
print(f"\n5-Fold CV:  Huber RMSE = {b_cv_rmse:.3f}   C2RCC RMSE = {b_cv_c2rcc:.3f}")
print("  Per reservoir:")
for res, v in sorted(b_cv_per.items()):
    print(f"    {res:20s}  n={v['n']:3d}  Huber={v['huber']:.3f}  C2RCC={v['c2rcc']:.3f}")

b_lo_rmse, b_lo_c2rcc, b_lo_per = run_loro(df_clean, "B-LORO")
print(f"\nLORO:       Huber RMSE = {b_lo_rmse:.3f}   C2RCC RMSE = {b_lo_c2rcc:.3f}")
print("  Per reservoir:")
for res, v in sorted(b_lo_per.items()):
    print(f"    {res:20s}  n={v['n']:3d}  Huber={v['huber']:.3f}  C2RCC={v['c2rcc']:.3f}")
print()


# ── 4. Scenario C — Train without Zújar, test on Zújar-clean ────────────
print("=" * 70)
print("4. SCENARIO C -- Train on 4 reservoirs (no Zujar), test on Zujar-clean")
print("=" * 70)

train_no_zujar = df[~zujar_mask].reset_index(drop=True)
zujar_clean = df[zujar_mask & ~bloom_mask].reset_index(drop=True)
zujar_full  = df[zujar_mask].reset_index(drop=True)

print(f"   Training samples: {len(train_no_zujar)}")
print(f"   Zújar-clean test: {len(zujar_clean)}")
print(f"   Zújar-full test:  {len(zujar_full)}")

# Rescaling from training data
params_c = calc_rescaling(train_no_zujar, train_no_zujar.index)
X_train_c = make_orig_features(train_no_zujar, params_c)
y_train_c = train_no_zujar['Medicion'].values

X_test_clean = make_orig_features(zujar_clean, params_c)
y_test_clean = zujar_clean['Medicion'].values

scaler_c = StandardScaler()
X_tr_c = scaler_c.fit_transform(X_train_c)
X_te_clean = scaler_c.transform(X_test_clean)

model_c = make_model()
model_c.fit(X_tr_c, y_train_c)
preds_clean = model_c.predict(X_te_clean)

c_rmse = rmse(y_test_clean, preds_clean)
c_c2rcc = rmse(y_test_clean, zujar_clean['C2RCC'].values)
print(f"\n   Huber RMSE on Zújar-clean: {c_rmse:.3f}")
print(f"   C2RCC RMSE on Zújar-clean: {c_c2rcc:.3f}")

# Show predictions vs actual for Zújar-clean
print("\n   Zújar-clean predictions:")
print(f"   {'Medicion':>10s} {'Predicted':>10s} {'C2RCC':>10s} {'Error':>10s}")
for i in range(len(zujar_clean)):
    err = preds_clean[i] - y_test_clean[i]
    print(f"   {y_test_clean[i]:10.2f} {preds_clean[i]:10.2f} "
          f"{zujar_clean['C2RCC'].iloc[i]:10.2f} {err:10.2f}")
print()


# ── 5. Scenario D — Train without Zújar, test on full Zújar ─────────────
print("=" * 70)
print("5. SCENARIO D — Train on 4 reservoirs, test on FULL Zújar (incl blooms)")
print("=" * 70)

X_test_full = make_orig_features(zujar_full, params_c)
y_test_full = zujar_full['Medicion'].values
X_te_full = scaler_c.transform(X_test_full)
preds_full = model_c.predict(X_te_full)

d_rmse = rmse(y_test_full, preds_full)
d_c2rcc = rmse(y_test_full, zujar_full['C2RCC'].values)
print(f"\n   Huber RMSE on full Zújar: {d_rmse:.3f}")
print(f"   C2RCC RMSE on full Zújar: {d_c2rcc:.3f}")

# Show bloom predictions specifically
print("\n   Bloom sample predictions:")
bloom_in_full = zujar_full[zujar_full['Medicion'] > 100]
for i in bloom_in_full.index:
    err = preds_full[i] - y_test_full[i]
    print(f"   Medicion={y_test_full[i]:.2f}  Predicted={preds_full[i]:.2f}  "
          f"C2RCC={zujar_full['C2RCC'].iloc[i]:.2f}  Error={err:.2f}")
print()


# ── 6. Summary table ────────────────────────────────────────────────────
print("=" * 70)
print("6. SUMMARY TABLE")
print("=" * 70)

# Extract Zújar-specific RMSE from scenarios A and B
a_zujar_cv = a_cv_per.get(zujar_name, {}).get('huber', np.nan)
a_zujar_lo = a_lo_per.get(zujar_name, {}).get('huber', np.nan)
b_zujar_cv = b_cv_per.get(zujar_name, {}).get('huber', np.nan)
b_zujar_lo = b_lo_per.get(zujar_name, {}).get('huber', np.nan)

header = f"{'Scenario':<45s} {'Overall':>8s} {'Zujar':>8s} {'C2RCC':>8s}"
print(f"\n{header}")
print("-" * len(header))
print(f"{'A: Full data, 5-fold CV':<45s} {a_cv_rmse:8.3f} {a_zujar_cv:8.3f} {a_cv_c2rcc:8.3f}")
print(f"{'A: Full data, LORO':<45s} {a_lo_rmse:8.3f} {a_zujar_lo:8.3f} {a_lo_c2rcc:8.3f}")
print(f"{'B: No blooms, 5-fold CV':<45s} {b_cv_rmse:8.3f} {b_zujar_cv:8.3f} {b_cv_c2rcc:8.3f}")
print(f"{'B: No blooms, LORO':<45s} {b_lo_rmse:8.3f} {b_zujar_lo:8.3f} {b_lo_c2rcc:8.3f}")
print(f"{'C: No-Zujar train -> Zujar-clean test':<45s} {'--':>8s} {c_rmse:8.3f} {c_c2rcc:8.3f}")
print(f"{'D: No-Zujar train -> full Zujar test':<45s} {'--':>8s} {d_rmse:8.3f} {d_c2rcc:8.3f}")

# Improvement percentages
print(f"\n--- Improvements (B vs A) ---")
cv_imp = (a_cv_rmse - b_cv_rmse) / a_cv_rmse * 100
lo_imp = (a_lo_rmse - b_lo_rmse) / a_lo_rmse * 100
zj_cv_imp = (a_zujar_cv - b_zujar_cv) / a_zujar_cv * 100 if not np.isnan(a_zujar_cv) else np.nan
zj_lo_imp = (a_zujar_lo - b_zujar_lo) / a_zujar_lo * 100 if not np.isnan(a_zujar_lo) else np.nan
print(f"  5-fold CV overall: {cv_imp:+.1f}%")
print(f"  LORO overall:      {lo_imp:+.1f}%")
print(f"  5-fold CV Zújar:   {zj_cv_imp:+.1f}%")
print(f"  LORO Zújar:        {zj_lo_imp:+.1f}%")

print(f"\n--- Bloom impact (D vs C on Zújar) ---")
bloom_impact = (d_rmse - c_rmse) / c_rmse * 100
print(f"  Adding blooms increases Zújar RMSE by {bloom_impact:+.1f}%")
print(f"  C (clean): {c_rmse:.3f}  →  D (with blooms): {d_rmse:.3f}")

print("\nDone.")
