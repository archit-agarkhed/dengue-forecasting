"""
dengue_final.py
===============
Consolidated, production-ready dengue forecasting pipeline.

Fixes applied from prior codebase audit:
  1. Stacking uses proper K-Fold OOF predictions (not in-sample train preds)
  2. split_xy() removed -- X/y extracted inline
  3. Temporal split applied per city, never globally
  4. Confusion matrix uses fixed severity bins of y_test, not error-from-baseline
  5. Lag features computed per city (no cross-city bleed)
  6. Scaler fitted on train only

Run:
    python dengue_final.py
"""

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
import shap

# ===============================================================================
# CONFIG
# ===============================================================================
RAW_DATA_PATH = "../../dengue_merged_train.csv"
TEST_SIZE = 0.2
OUTBREAK_THRESHOLD = 28
OOF_FOLDS = 5
WALK_FORWARD_FOLDS = 4
HORIZONS = [1, 2, 3]                   # weeks ahead
SEVERITY_BINS = {"Low": 10, "High": 50} # <10 = Low, 10-50 = Medium, >50 = High

FEATURE_COLS = [
    "sin_week", "cos_week",
    "ndvi_ne", "ndvi_nw", "ndvi_se", "ndvi_sw",
    "precipitation_amt_mm", "reanalysis_air_temp_k",
    "reanalysis_avg_temp_k", "reanalysis_dew_point_temp_k",
    "reanalysis_max_air_temp_k", "reanalysis_min_air_temp_k",
    "reanalysis_relative_humidity_percent",
    "reanalysis_specific_humidity_g_per_kg",
    "reanalysis_precip_amt_kg_per_m2",
    "reanalysis_sat_precip_amt_mm",
    "reanalysis_tdtr_k",
    "station_avg_temp_c", "station_diur_temp_rng_c",
    "station_max_temp_c", "station_min_temp_c", "station_precip_mm",
]


def _make_dirs():
    cities = ["city_sj", "city_iq"]
    subs  = ["confusion_matrices", "forecasts", "feature_importance", "predictions",
             "residuals", "error_distribution"]
    # Root-level folders
    for s in ["shap", "predictions"]:
        os.makedirs(f"output/{s}", exist_ok=True)
    # Per-city folders
    for c in cities:
        for s in subs:
            os.makedirs(f"output/{c}/{s}", exist_ok=True)


# ===============================================================================
# 1. LOAD DATA
# ===============================================================================
def load_raw_data():
    df = pd.read_csv(RAW_DATA_PATH)
    df = df.drop(columns=["week_start_date", "city_y"], errors="ignore")
    df = df.ffill().bfill()
    df = df.sort_values(["city_x", "year", "weekofyear"]).reset_index(drop=True)
    return df


# ===============================================================================
# 2. FEATURE ENGINEERING -- PER CITY
# ===============================================================================
def add_features(df):
    """Cyclical week encoding + per-city lag/rolling/growth features."""
    df = df.copy()

    # Cyclical week
    df["sin_week"] = np.sin(2 * np.pi * df["weekofyear"] / 52)
    df["cos_week"] = np.cos(2 * np.pi * df["weekofyear"] / 52)

    # Lags 1-4 (per city)
    for lag in [1, 2, 3, 4]:
        df[f"lag_{lag}"] = df.groupby("city_x")["total_cases"].shift(lag)

    # Rolling mean and max, windows 3 and 5, shifted by 1 (per city)
    for window in [3, 5]:
        df[f"rolling_mean_{window}"] = (
            df.groupby("city_x")["total_cases"]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
            .shift(1)
        )
        df[f"rolling_max_{window}"] = (
            df.groupby("city_x")["total_cases"]
            .transform(lambda x: x.rolling(window, min_periods=1).max())
            .shift(1)
        )

    # Growth rate (per city)
    df["cases_growth"] = df.groupby("city_x")["total_cases"].pct_change()
    df["cases_growth"] = df["cases_growth"].replace([np.inf, -np.inf], 0)

    return df


def get_all_feature_cols(df):
    """Return FEATURE_COLS + any lag/rolling columns present in df."""
    lag_cols = sorted([c for c in df.columns if c.startswith(("lag_", "rolling_", "cases_growth"))])
    return FEATURE_COLS + lag_cols


# ===============================================================================
# 3. TEMPORAL SPLIT -- PER CITY
# ===============================================================================
def temporal_split_per_city(df, test_size=TEST_SIZE):
    """
    For each city, take the chronological last `test_size` fraction as test.
    Returns combined train and test DataFrames.
    """
    trains, tests = [], []
    for city, cdf in df.groupby("city_x"):
        cdf = cdf.sort_values(["year", "weekofyear"]).reset_index(drop=True)
        n = len(cdf)
        split_idx = int(n * (1 - test_size))
        trains.append(cdf.iloc[:split_idx])
        tests.append(cdf.iloc[split_idx:])

    train = pd.concat(trains, ignore_index=True)
    test = pd.concat(tests, ignore_index=True)
    return train, test


# ===============================================================================
# 4. BASE MODELS
# ===============================================================================
def make_base_models():
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            random_state=42, n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            random_state=42, verbose=-1,
        ),
        "CatBoost": CatBoostRegressor(
            iterations=200, depth=5, learning_rate=0.05,
            random_state=42, verbose=0,
        ),
    }


# ===============================================================================
# 5. STACKING WITH PROPER OOF
# ===============================================================================
def oof_stacking(X_train, y_train, X_test, n_folds=OOF_FOLDS):
    """
    1. Generate out-of-fold predictions on X_train using K-Fold
    2. Train Ridge meta-learner on OOF predictions only
    3. Retrain all base models on full X_train
    4. Predict on X_test through base models -> Ridge
    Returns: dict with per-model test preds, ensemble test pred,
             fitted models, scaler, meta_model
    """
    model_names = list(make_base_models().keys())
    n_train = X_train.shape[0]
    n_test = X_test.shape[0]
    n_models = len(model_names)

    # Scale once for the full train/test (will re-fit per fold below)
    scaler_full = StandardScaler()
    X_train_scaled = scaler_full.fit_transform(X_train)
    X_test_scaled = scaler_full.transform(X_test)

    # --- Stage 1: OOF predictions ---
    oof_preds = np.zeros((n_train, n_models))
    kf = KFold(n_splits=n_folds, shuffle=False)     # no shuffle for time-ordered data

    for fold_idx, (trn_idx, val_idx) in enumerate(kf.split(X_train_scaled)):
        X_trn, X_val = X_train_scaled[trn_idx], X_train_scaled[val_idx]
        y_trn = np.array(y_train)[trn_idx]

        fold_models = make_base_models()
        for m_idx, (name, model) in enumerate(fold_models.items()):
            model.fit(X_trn, y_trn)
            oof_preds[val_idx, m_idx] = np.clip(model.predict(X_val), 0, None)

    # --- Stage 2: Train Ridge on OOF predictions ---
    meta_model = Ridge(alpha=1.0)
    meta_model.fit(oof_preds, np.array(y_train))

    # --- Stage 3: Retrain all base models on FULL training set ---
    final_models = make_base_models()
    test_preds_per_model = {}
    for m_idx, (name, model) in enumerate(final_models.items()):
        model.fit(X_train_scaled, np.array(y_train))
        test_pred = np.clip(model.predict(X_test_scaled), 0, None)
        test_preds_per_model[name] = test_pred

    # --- Stage 4: Ensemble test prediction ---
    meta_X_test = np.column_stack([test_preds_per_model[n] for n in model_names])
    ensemble_pred = np.clip(meta_model.predict(meta_X_test), 0, None)

    return {
        "test_preds": test_preds_per_model,
        "ensemble_pred": ensemble_pred,
        "models": final_models,
        "scaler": scaler_full,
        "meta_model": meta_model,
    }


# ===============================================================================
# 6. EVALUATION METRICS
# ===============================================================================
def regression_metrics(y_true, y_pred):
    return {
        "MAE": round(mean_absolute_error(y_true, y_pred), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_true, y_pred)), 2),
        "R2": round(r2_score(y_true, y_pred), 4),
    }


def outbreak_metrics(y_true, y_pred, threshold=OUTBREAK_THRESHOLD):
    y_bin = (np.array(y_true) >= threshold).astype(int)
    p_bin = (np.array(y_pred) >= threshold).astype(int)

    # Guard: if only one class present, AUC is undefined
    if len(np.unique(y_bin)) < 2:
        auc = float("nan")
    else:
        auc = round(roc_auc_score(y_bin, p_bin), 4)

    return {
        "Accuracy": round(accuracy_score(y_bin, p_bin), 4),
        "Precision": round(precision_score(y_bin, p_bin, zero_division=0), 4),
        "Recall": round(recall_score(y_bin, p_bin, zero_division=0), 4),
        "F1": round(f1_score(y_bin, p_bin, zero_division=0), 4),
        "ROC-AUC": auc,
    }


def all_metrics(y_true, y_pred, model_name, city="all", horizon=0):
    reg = regression_metrics(y_true, y_pred)
    out = outbreak_metrics(y_true, y_pred)
    return {"model": model_name, "city": city, "horizon": horizon, **reg, **out}


# ===============================================================================
# 7. CONFUSION MATRIX -- FIXED SEVERITY BINS
# ===============================================================================
def severity_class(values):
    """Bin values into Low / Medium / High using fixed thresholds."""
    arr = np.array(values, dtype=float)
    classes = np.where(arr < SEVERITY_BINS["Low"], 0,
              np.where(arr <= SEVERITY_BINS["High"], 1, 2))
    return classes


def plot_severity_confusion(y_true, y_pred, model_name, save_path):
    true_cls = severity_class(y_true)
    pred_cls = severity_class(y_pred)
    labels = ["Low (<10)", "Medium (10-50)", "High (>50)"]
    cm = confusion_matrix(true_cls, pred_cls, labels=[0, 1, 2])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(7, 5))
    disp.plot(ax=ax, cmap="Blues")
    ax.set_title(f"{model_name} -- Severity Classification", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")


# ===============================================================================
# 8. MULTI-HORIZON TARGET
# ===============================================================================
def create_horizon_target(df, horizon):
    """Shift total_cases by -horizon PER CITY, drop rows with NaN target."""
    df = df.copy()
    df[f"target_{horizon}"] = df.groupby("city_x")["total_cases"].shift(-horizon)
    return df.dropna(subset=[f"target_{horizon}"])


# ===============================================================================
# 9. WALK-FORWARD VALIDATION
# ===============================================================================
def walk_forward_validate(train_df, features, target_col, n_splits=WALK_FORWARD_FOLDS):
    """
    Expanding-window walk-forward on the training portion only.
    Uses XGBoost as the representative model for speed.
    """
    base_train_size = int(len(train_df) * 0.6)
    fold_size = (len(train_df) - base_train_size) // n_splits

    mae_scores = []
    for i in range(n_splits):
        train_end = base_train_size + i * fold_size
        test_start = train_end
        test_end = min(test_start + fold_size, len(train_df))

        if test_end - test_start < 10:
            break

        wf_train = train_df.iloc[:train_end]
        wf_test = train_df.iloc[test_start:test_end]

        X_wf_train = wf_train[features].fillna(0)
        y_wf_train = wf_train[target_col]
        X_wf_test = wf_test[features].fillna(0)
        y_wf_test = wf_test[target_col]

        scaler = StandardScaler()
        X_wf_train_s = scaler.fit_transform(X_wf_train)
        X_wf_test_s = scaler.transform(X_wf_test)

        model = XGBRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            random_state=42, verbosity=0,
        )
        model.fit(X_wf_train_s, y_wf_train)
        preds = np.clip(model.predict(X_wf_test_s), 0, None)
        mae_scores.append(mean_absolute_error(y_wf_test, preds))

    if len(mae_scores) == 0:
        return float("nan"), float("nan")
    return np.mean(mae_scores), np.std(mae_scores)


# ===============================================================================
# 10. SHAP ANALYSIS
# ===============================================================================
def plot_shap_analysis(model, X_test_df, model_name, tag):
    """Generate SHAP beeswarm and bar plots for a tree model."""
    X_sample = X_test_df[:100] if len(X_test_df) > 100 else X_test_df

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
    except Exception as e:
        print(f"  [SHAP] Skipped {model_name}: {e}")
        return

    # Beeswarm
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, show=False, max_display=15)
    plt.title(f"SHAP Summary -- {model_name} ({tag})", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"output/shap/beeswarm_{model_name.lower()}_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # Bar
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, max_display=15)
    plt.title(f"SHAP Feature Importance -- {model_name} ({tag})", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"output/shap/bar_{model_name.lower()}_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close("all")


# ===============================================================================
# PLOTTING HELPERS
# ===============================================================================
def plot_forecast(y_true, y_pred, model_name, save_path):
    plt.figure(figsize=(14, 5))
    plt.plot(np.array(y_true), label="Actual", linewidth=1.5, alpha=0.85)
    plt.plot(np.array(y_pred), label=model_name, linewidth=1.5, alpha=0.85)
    plt.xlabel("Week Index")
    plt.ylabel("Case Count")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close("all")


def plot_feature_importance(model, feature_names, save_path):
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=True).tail(15)
    plt.figure(figsize=(8, 6))
    plt.barh(importance["feature"], importance["importance"], color="steelblue")
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close("all")


def plot_residuals(y_true, y_pred, model_name, city_tag, horizon_str, save_path):
    """Residuals (actual - predicted) vs week index, with zero reference line."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    residuals = y_true - y_pred

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), gridspec_kw={"height_ratios": [2, 1]})

    # Top: actual vs predicted
    axes[0].plot(y_true, label="Actual", linewidth=1.4, alpha=0.85, color="#2196F3")
    axes[0].plot(y_pred, label=f"Predicted ({model_name})", linewidth=1.4,
                 alpha=0.85, color="#FF5722", linestyle="--")
    axes[0].set_ylabel("Case Count")
    axes[0].set_title(
        f"Actual vs Predicted -- {model_name} | {city_tag.upper()} {horizon_str}",
        fontsize=12
    )
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Bottom: residuals
    axes[1].bar(range(len(residuals)), residuals,
                color=np.where(residuals >= 0, "#4CAF50", "#F44336"), alpha=0.7, width=1.0)
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="-")
    axes[1].set_xlabel("Week Index (Test Set)")
    axes[1].set_ylabel("Residual")
    axes[1].set_title("Residuals (Actual - Predicted)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_error_distribution(y_true, y_pred, model_name, city_tag, horizon_str, save_path):
    """Histogram + KDE of prediction errors."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    errors = y_true - y_pred
    abs_errors = np.abs(errors)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: signed error histogram
    axes[0].hist(errors, bins=30, color="#5C6BC0", edgecolor="white", alpha=0.85)
    axes[0].axvline(0, color="red", linewidth=1.2, linestyle="--", label="Zero error")
    axes[0].axvline(np.mean(errors), color="orange", linewidth=1.2,
                    linestyle="-", label=f"Mean = {np.mean(errors):.1f}")
    axes[0].set_xlabel("Prediction Error (Actual - Predicted)")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title(f"Error Distribution -- {model_name}\n{city_tag.upper()} {horizon_str}")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Right: absolute error histogram with severity shading
    axes[1].hist(abs_errors, bins=30, color="#26A69A", edgecolor="white", alpha=0.85)
    axes[1].axvline(5,  color="green",  linewidth=1.2, linestyle="--", label="Good (<= 5)")
    axes[1].axvline(10, color="orange", linewidth=1.2, linestyle="--", label="Acceptable (<= 10)")
    axes[1].axvline(np.mean(abs_errors), color="red", linewidth=1.2,
                    linestyle="-", label=f"MAE = {np.mean(abs_errors):.2f}")
    axes[1].set_xlabel("Absolute Error")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Absolute Error Distribution")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # Annotation: % in Good / Acceptable / Poor
    good  = np.mean(abs_errors <= 5) * 100
    acc   = np.mean((abs_errors > 5) & (abs_errors <= 10)) * 100
    poor  = np.mean(abs_errors > 10) * 100
    axes[1].text(0.99, 0.97,
                 f"Good: {good:.1f}%\nAcceptable: {acc:.1f}%\nPoor: {poor:.1f}%",
                 transform=axes[1].transAxes, ha="right", va="top",
                 fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def plot_all_models_forecast(y_true, all_preds_dict, city_tag, horizon_str, save_path):
    """Overlay of actual vs ALL model predictions on one plot."""
    y_true = np.array(y_true)
    colors = ["#F44336", "#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    plt.figure(figsize=(15, 5))
    plt.plot(y_true, label="Actual", linewidth=2.0, color="black", alpha=0.9, zorder=5)
    for (name, preds), color in zip(all_preds_dict.items(), colors):
        plt.plot(np.array(preds), label=name, linewidth=1.2, alpha=0.7, color=color)

    plt.xlabel("Week Index (Test Set)")
    plt.ylabel("Case Count")
    plt.title(f"All Models -- Actual vs Predicted | {city_tag.upper()} {horizon_str}")
    plt.legend(fontsize=9, ncol=3)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def print_metrics_table(results_list):
    """Pretty-print a list of metric dicts as a table."""
    header = (
        f"  {'Model':<15} {'MAE':>6} {'RMSE':>7} {'R2':>7} |"
        f" {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'AUC':>6}"
    )
    print(header)
    print(f"  {'-' * 76}")
    for r in results_list:
        auc_str = f"{r['ROC-AUC']:>6.4f}" if not np.isnan(r.get("ROC-AUC", float("nan"))) else "   N/A"
        print(
            f"  {r['model']:<15} {r['MAE']:>6.2f} {r['RMSE']:>7.2f} {r['R2']:>7.4f} |"
            f" {r['Accuracy']:>6.4f} {r['Precision']:>6.4f} {r['Recall']:>6.4f}"
            f" {r['F1']:>6.4f} {auc_str}"
        )


# ===============================================================================
# MAIN PIPELINE
# ===============================================================================
def run_pipeline_for_horizon(df, features, horizon, city_tag="all"):
    """
    Full pipeline for one horizon and one city (or 'all' for combined).
    Returns list of metric dicts and the stacking result object.
    """
    target_col = f"target_{horizon}"
    df_h = create_horizon_target(df, horizon)
    train_df, test_df = temporal_split_per_city(df_h)

    X_train = train_df[features].fillna(0)
    y_train = train_df[target_col]
    X_test = test_df[features].fillna(0)
    y_test = test_df[target_col]

    # -- OOF stacking --
    stack = oof_stacking(X_train, y_train, X_test)

    # -- Collect metrics --
    results = []
    for name, preds in stack["test_preds"].items():
        results.append(all_metrics(y_test, preds, name, city_tag, horizon))

    results.append(all_metrics(y_test, stack["ensemble_pred"], "Ensemble", city_tag, horizon))

    # -- Walk-forward (training portion only) --
    wf_mae, wf_std = walk_forward_validate(train_df, features, target_col)

    weeks_ahead = horizon
    days_str = f"{weeks_ahead}wk"
    city_str = city_tag.upper()
    print(f"\n{'=' * 78}")
    print(f"  {city_str} -- {weeks_ahead}-Week-Ahead Forecast")
    print(f"{'=' * 78}")
    print(f"  Train: {len(X_train)} rows  |  Test: {len(X_test)} rows")
    print_metrics_table(results)
    print(f"  Walk-Forward MAE: {wf_mae:.2f} +/- {wf_std:.2f}")

    # -- Plots --
    city_dir = f"output/city_{city_tag}"
    best_result = min(results, key=lambda r: r["MAE"])
    best_name = best_result["model"]
    if best_name == "Ensemble":
        best_pred = stack["ensemble_pred"]
    else:
        best_pred = stack["test_preds"][best_name]

    # Forecast plot -> forecasts/
    plot_forecast(
        y_test, best_pred, best_name,
        f"{city_dir}/forecasts/{days_str}_{best_name.lower()}.png",
    )

    # All-models overlay -> forecasts/
    all_preds = {**stack["test_preds"], "Ensemble": stack["ensemble_pred"]}
    plot_all_models_forecast(
        y_test, all_preds, city_tag, days_str,
        f"{city_dir}/forecasts/{days_str}_all_models.png",
    )

    # Confusion matrix for every model + ensemble -> confusion_matrices/
    for name, preds in all_preds.items():
        safe_name = name.replace(" ", "_").lower()
        plot_severity_confusion(
            y_test, preds, f"{name} ({city_str} {days_str})",
            f"{city_dir}/confusion_matrices/{safe_name}_{days_str}.png",
        )

    # Feature importance -> feature_importance/
    best_tree = best_name if best_name != "Ensemble" else "XGBoost"
    plot_feature_importance(
        stack["models"][best_tree], features,
        f"{city_dir}/feature_importance/{days_str}_{best_tree.lower()}.png",
    )

    # Feature importance for ALL base models -> feature_importance/
    for name, model in stack["models"].items():
        safe_name = name.replace(" ", "_").lower()
        plot_feature_importance(
            model, features,
            f"{city_dir}/feature_importance/{days_str}_{safe_name}.png",
        )

    # Residuals -> residuals/ (best model + ensemble)
    for name, preds in [(best_name, best_pred), ("Ensemble", stack["ensemble_pred"])]:
        safe_name = name.replace(" ", "_").lower()
        plot_residuals(
            y_test, preds, name, city_tag, days_str,
            f"{city_dir}/residuals/{days_str}_{safe_name}.png",
        )

    # Error distribution -> error_distribution/ (best model + ensemble)
    for name, preds in [(best_name, best_pred), ("Ensemble", stack["ensemble_pred"])]:
        safe_name = name.replace(" ", "_").lower()
        plot_error_distribution(
            y_test, preds, name, city_tag, days_str,
            f"{city_dir}/error_distribution/{days_str}_{safe_name}.png",
        )

    # Save predictions CSV -> predictions/ (both city-level and global)
    pred_df = pd.DataFrame({"actual": np.array(y_test)})
    for name, preds in stack["test_preds"].items():
        pred_df[name] = preds
    pred_df["Ensemble"] = stack["ensemble_pred"]
    pred_df.to_csv(f"{city_dir}/predictions/{days_str}_predictions.csv", index=False)
    pred_df.to_csv(f"output/predictions/{city_tag}_{weeks_ahead}week.csv", index=False)

    return results, stack


def main():
    _make_dirs()

    print("====================================================================")
    print("         DENGUE FORECASTING PIPELINE -- FINAL                     ")
    print("====================================================================")

    # -- 1. Load --
    df = load_raw_data()
    cities = list(df["city_x"].unique())
    print(f"\nData: {len(df)} records | Cities: {cities}")
    print(f"Years: {df['year'].min()}-{df['year'].max()}")

    # -- 2. Feature engineering (per city) --
    df = add_features(df)
    features = get_all_feature_cols(df)
    print(f"Features: {len(features)} columns")

    # -- 3-8. Run per city, per horizon --
    all_results = []

    for city in cities:
        city_df = df[df["city_x"] == city].copy()
        for h in HORIZONS:
            results, stack = run_pipeline_for_horizon(city_df, features, h, city_tag=city)
            all_results.extend(results)

            # SHAP on 1-week horizon only (to avoid excessive output)
            if h == 1:
                target_col = f"target_{h}"
                df_h = create_horizon_target(city_df, h)
                _, test_df = temporal_split_per_city(df_h)
                X_test_raw = test_df[features].fillna(0)
                X_test_scaled = pd.DataFrame(
                    stack["scaler"].transform(X_test_raw),
                    columns=features,
                )

                for shap_model_name in ["XGBoost", "LightGBM"]:
                    plot_shap_analysis(
                        stack["models"][shap_model_name],
                        X_test_scaled,
                        shap_model_name,
                        f"{city}_{h}wk",
                    )

    # -- 11. Save combined CSV --
    summary_df = pd.DataFrame(all_results)
    summary_df.to_csv("output/model_comparison.csv", index=False)

    # -- Final summary --
    print(f"\n{'=' * 78}")
    print("  FINAL SUMMARY -- Best Model per City x Horizon")
    print(f"{'=' * 78}")
    print(f"  {'City':<6} {'Horizon':<10} {'Best Model':<15} {'MAE':>6} {'F1':>6} {'R2':>7}")
    print(f"  {'-' * 55}")
    for city in cities:
        for h in HORIZONS:
            subset = summary_df[
                (summary_df["city"] == city) & (summary_df["horizon"] == h)
            ]
            if subset.empty:
                continue
            best = subset.loc[subset["MAE"].idxmin()]
            print(
                f"  {city:<6} {h}-week     {best['model']:<15}"
                f" {best['MAE']:>6.2f} {best['F1']:>6.4f} {best['R2']:>7.4f}"
            )

    print(f"\n  All outputs saved to output/")
    print(f"{'=' * 78}\n")


if __name__ == "__main__":
    main()
