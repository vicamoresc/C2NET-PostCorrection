#!/usr/bin/env python3
"""
Hyperparameter tuning for the three correction models (Huber, MLP, RF).

Uses 5-fold CV on the pooled dataset with orig features (k=3, rescaled).
Compares optimal hyperparameters against the fixed values used in the paper.

Grid search is deliberately conservative to avoid overfitting on N=252.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.pipeline import Pipeline
import sys
import io
import warnings
warnings.filterwarnings('ignore')

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import os
DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "resultados_todos.csv")


def load_data():
    df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    for col in ['C2RCC', 'C2X', 'C2XC', 'Medicion']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['C2RCC', 'C2X', 'C2XC', 'Medicion']).reset_index(drop=True)
    return df


def rescaling_params(df_subset):
    sigma = df_subset['C2RCC'].std()
    mu = df_subset['C2RCC'].mean()
    c2x_s = sigma / df_subset['C2X'].std()
    c2x_o = mu - df_subset['C2X'].mean() * c2x_s
    c2xc_s = sigma / df_subset['C2XC'].std()
    c2xc_o = mu - df_subset['C2XC'].mean() * c2xc_s
    return c2x_s, c2x_o, c2xc_s, c2xc_o


def build_orig(df_subset, params):
    c2x_s, c2x_o, c2xc_s, c2xc_o = params
    return np.column_stack([
        df_subset['C2RCC'].values,
        df_subset['C2X'].values * c2x_s + c2x_o,
        df_subset['C2XC'].values * c2xc_s + c2xc_o,
    ])


def rmse_scorer(y_true, y_pred):
    return -np.sqrt(mean_squared_error(y_true, y_pred))


def main():
    df = load_data()
    print(f"Dataset: {len(df)} samples\n")

    # Build features using full-dataset rescaling for grid search
    # (proper per-fold rescaling is done in final evaluation, not during tuning)
    params = rescaling_params(df)
    X = build_orig(df, params)
    y = df['Medicion'].values

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scorer = make_scorer(rmse_scorer)  # negative RMSE (higher=better for sklearn)

    # ══════════════════════════════════════════════════════════════════════
    # HUBER
    # ══════════════════════════════════════════════════════════════════════
    print("=" * 70)
    print("HUBER REGRESSION")
    print("=" * 70)

    huber_grid = {
        'epsilon': [1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0],
        'alpha':   [1e-5, 1e-4, 1e-3, 1e-2],
        'max_iter': [200, 500, 1000],
    }

    gs_huber = GridSearchCV(
        HuberRegressor(), huber_grid, cv=cv, scoring=scorer,
        refit=True, return_train_score=True, n_jobs=-1
    )
    gs_huber.fit(X_scaled, y)

    print(f"\nPaper values:   epsilon=1.35, alpha=1e-4 (default), max_iter=200")
    print(f"Best found:     {gs_huber.best_params_}")
    print(f"Best RMSE:      {-gs_huber.best_score_:.4f}")

    # Evaluate paper config
    paper_huber = HuberRegressor(epsilon=1.35, max_iter=200)
    from sklearn.model_selection import cross_val_score
    paper_scores = cross_val_score(paper_huber, X_scaled, y, cv=cv, scoring=scorer)
    print(f"Paper RMSE:     {-paper_scores.mean():.4f}")
    print(f"Difference:     {(-paper_scores.mean()) - (-gs_huber.best_score_):.4f}")

    # Top 5 configs
    results_h = pd.DataFrame(gs_huber.cv_results_)
    results_h = results_h.sort_values('rank_test_score')
    print("\nTop 5 configurations:")
    for i, (_, row) in enumerate(results_h.head(5).iterrows()):
        print(f"  {i+1}. RMSE={-row['mean_test_score']:.4f}  "
              f"eps={row['param_epsilon']}, alpha={row['param_alpha']}, "
              f"max_iter={row['param_max_iter']}")

    # ══════════════════════════════════════════════════════════════════════
    # MLP
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("MLP (Multi-Layer Perceptron)")
    print("=" * 70)

    mlp_grid = {
        'hidden_layer_sizes': [(25,), (50,), (50, 25), (100, 50), (50, 25, 10)],
        'alpha': [1e-5, 1e-4, 1e-3, 1e-2],
        'learning_rate_init': [0.001, 0.01],
        'max_iter': [1000],
        'early_stopping': [True],
        'random_state': [42],
    }

    gs_mlp = GridSearchCV(
        MLPRegressor(), mlp_grid, cv=cv, scoring=scorer,
        refit=True, return_train_score=True, n_jobs=-1
    )
    gs_mlp.fit(X_scaled, y)

    print(f"\nPaper values:   hidden=(50,25), alpha=1e-4 (default), max_iter=1000, early_stopping=True")
    print(f"Best found:     {gs_mlp.best_params_}")
    print(f"Best RMSE:      {-gs_mlp.best_score_:.4f}")

    paper_mlp = MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=1000,
                             early_stopping=True, random_state=42)
    paper_scores = cross_val_score(paper_mlp, X_scaled, y, cv=cv, scoring=scorer)
    print(f"Paper RMSE:     {-paper_scores.mean():.4f}")
    print(f"Difference:     {(-paper_scores.mean()) - (-gs_mlp.best_score_):.4f}")

    results_m = pd.DataFrame(gs_mlp.cv_results_)
    results_m = results_m.sort_values('rank_test_score')
    print("\nTop 5 configurations:")
    for i, (_, row) in enumerate(results_m.head(5).iterrows()):
        print(f"  {i+1}. RMSE={-row['mean_test_score']:.4f}  "
              f"hidden={row['param_hidden_layer_sizes']}, "
              f"alpha={row['param_alpha']}, "
              f"lr={row['param_learning_rate_init']}")

    # ══════════════════════════════════════════════════════════════════════
    # RANDOM FOREST
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("RANDOM FOREST")
    print("=" * 70)

    rf_grid = {
        'n_estimators': [50, 100, 200, 300, 500],
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'random_state': [42],
    }

    gs_rf = GridSearchCV(
        RandomForestRegressor(), rf_grid, cv=cv, scoring=scorer,
        refit=True, return_train_score=True, n_jobs=-1
    )
    gs_rf.fit(X_scaled, y)

    print(f"\nPaper values:   n_estimators=200, max_depth=15")
    print(f"Best found:     {gs_rf.best_params_}")
    print(f"Best RMSE:      {-gs_rf.best_score_:.4f}")

    paper_rf = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)
    paper_scores = cross_val_score(paper_rf, X_scaled, y, cv=cv, scoring=scorer)
    print(f"Paper RMSE:     {-paper_scores.mean():.4f}")
    print(f"Difference:     {(-paper_scores.mean()) - (-gs_rf.best_score_):.4f}")

    results_r = pd.DataFrame(gs_rf.cv_results_)
    results_r = results_r.sort_values('rank_test_score')
    print("\nTop 5 configurations:")
    for i, (_, row) in enumerate(results_r.head(5).iterrows()):
        print(f"  {i+1}. RMSE={-row['mean_test_score']:.4f}  "
              f"n_est={row['param_n_estimators']}, "
              f"max_d={row['param_max_depth']}, "
              f"min_split={row['param_min_samples_split']}, "
              f"min_leaf={row['param_min_samples_leaf']}")

    # ══════════════════════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("RESUMEN COMPARATIVO")
    print("=" * 70)
    print(f"\n{'Modelo':<10} {'RMSE paper':>12} {'RMSE optimo':>13} {'Diferencia':>12} {'Cambio%':>9}")
    print("-" * 58)

    for name, gs, paper_model in [
        ('Huber', gs_huber, HuberRegressor(epsilon=1.35, max_iter=200)),
        ('MLP', gs_mlp, MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=1000,
                                      early_stopping=True, random_state=42)),
        ('RF', gs_rf, RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42)),
    ]:
        paper_sc = cross_val_score(paper_model, X_scaled, y, cv=cv, scoring=scorer)
        paper_rmse = -paper_sc.mean()
        best_rmse = -gs.best_score_
        diff = paper_rmse - best_rmse
        pct = diff / paper_rmse * 100
        print(f"{name:<10} {paper_rmse:>12.4f} {best_rmse:>13.4f} {diff:>+12.4f} {pct:>+8.2f}%")


if __name__ == '__main__':
    main()
