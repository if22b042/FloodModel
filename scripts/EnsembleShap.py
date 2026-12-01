

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils import resample
import re
import xgboost as xgb
import shap
import joblib
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# -------------------------------
# 0. Utilities & rolling window generator
# -------------------------------
def generate_rolling_window(daily_df: pd.DataFrame,
                            static_df: pd.DataFrame,
                            dynamic_vars: List[str],
                            window_sizes: List[int],
                            date_col: str = "Date",
                            target_col: str = "Target") -> Tuple[pd.DataFrame, pd.Series]:
    d = daily_df.copy()
    s = static_df.copy()

    if date_col in d.columns:
        d[date_col] = pd.to_datetime(d[date_col])
        d = d.sort_values(date_col).reset_index(drop=True)
        s = s.reindex(d.index).reset_index(drop=True)

    X = pd.DataFrame(index=d.index)

    # add static features (drop target/date/geometry if present)
    for col in s.columns:
        if col not in [target_col, date_col, "geometry"]:
            X[col] = s[col].values

    # add rolling stats for dynamic vars
    for var in dynamic_vars:
        if var not in d.columns:
            raise ValueError(f"Missing variable '{var}' in daily_df")
        
        for w in window_sizes:
            if w == 0:
                # day0 raw value
                X[f"{var}_day0"] = d[var].values
            else:
                roll = d[var].rolling(window=w, min_periods=1)
                X[f"{var}_sum_{w}d"]  = roll.sum().values
                X[f"{var}_mean_{w}d"] = roll.mean().values
                X[f"{var}_std_{w}d"]  = roll.std().fillna(0).values
                X[f"{var}_min_{w}d"]  = roll.min().values
                X[f"{var}_max_{w}d"]  = roll.max().values

    y = d[target_col].reset_index(drop=True)
    return X.fillna(0), y


# -------------------------------
# 1. Model training helpers
# Each train_* returns {"model": fitted_model, "meta": optional}
# -------------------------------
def train_rf_classifier(X: pd.DataFrame, y: pd.Series, **kwargs) -> Dict:
    """Train a RandomForestClassifier with sensible defaults."""
    n_estimators = kwargs.get("n_estimators", 200)
    random_state = kwargs.get("random_state", 42)
    model = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=random_state)
    model.fit(X, y)
    return {"model": model}


def train_ridge_classifier(X: pd.DataFrame, y: pd.Series, **kwargs) -> Dict:
    """
    Train a RidgeClassifier and wrap with CalibratedClassifierCV to provide predict_proba.
    Calibration with 'sigmoid' gives reasonable probabilities via Platt scaling.
    """
    random_state = kwargs.get("random_state", 42)
    base = RidgeClassifier()  # linear classifier
    # Calibrate to get predict_proba
    calib = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    calib.fit(X, y)
    return {"model": calib, "base": base}


def train_gpc_classifier(X: pd.DataFrame, y: pd.Series, **kwargs) -> Dict:
    """
    Train GaussianProcessClassifier. Note: can be slow for large n.
    Use default RBF kernel; scale down data beforehand or subsample if too slow.
    """
    random_state = kwargs.get("random_state", 42)
    model = GaussianProcessClassifier(random_state=random_state, max_iter_predict=100)
    model.fit(X, y)
    return {"model": model}


def train_xgb_classifier(X: pd.DataFrame, y: pd.Series, **kwargs) -> Dict:
    """Train XGBoost classifier with default params; user can adjust as needed."""
    random_state = kwargs.get("random_state", 42)
    model = xgb.XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric="logloss", random_state=random_state, n_jobs=-1)
    model.fit(X, y)
    return {"model": model}


# -------------------------------
# 2. Main pipeline
# -------------------------------
def main():
    daily = pd.read_csv("features/features_daily_correct.csv")
    static = pd.read_csv("features/features_static_correct.csv")

    y = daily['Target']

    # drop metadata columns
    X = daily.drop(columns=['Date', 'Target', 'Longitude', 'Latitude'])

    # merge static features (drop target if present)
    static = static.drop(columns=['Target', 'Longitude','Date'], errors='ignore')
    X = pd.concat([X.reset_index(drop=True), static.reset_index(drop=True)], axis=1)

    X = X.fillna(0)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # Split off a final untouched test set
    X_train, X_final, y_train, y_final = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    base_models = {
        "RandomForest": train_rf_classifier,
        "Ridge": train_ridge_classifier,
        "GaussianProcess": train_gpc_classifier,
        "XGBoost": train_xgb_classifier
    }

    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    meta_features = np.zeros((len(y_train), len(base_models)))
    meta_test = np.zeros((len(y_final), len(base_models)))

    X_train_df = X_train.reset_index(drop=True)
    y_train_ser = y_train.reset_index(drop=True)
    X_final_df = X_final.reset_index(drop=True)
    y_final_ser = y_final.reset_index(drop=True)

    for m_idx, (name, train_func) in enumerate(base_models.items()):
        print(f"\n=== Out-of-fold for {name} ===")
        test_fold_preds = []
        oof_preds = np.zeros(len(y_train_ser))

        for fold_i, (train_idx, val_idx) in enumerate(kfold.split(X_train_df, y_train_ser)):
            print(f"  Fold {fold_i+1}/{kfold.n_splits}")
            X_tr = X_train_df.iloc[train_idx]
            X_val = X_train_df.iloc[val_idx]
            y_tr = y_train_ser.iloc[train_idx]
            y_val = y_train_ser.iloc[val_idx]

            # Train
            res = train_func(X_tr, y_tr, random_state=42)
            model = res["model"]

            # predict_proba
            if hasattr(model, "predict_proba"):
                val_proba = model.predict_proba(X_val)[:, 1]
                test_proba = model.predict_proba(X_final_df)[:, 1]
            else:
                val_proba = model.predict(X_val)
                test_proba = model.predict(X_final_df)

            meta_features[val_idx, m_idx] = val_proba
            test_fold_preds.append(test_proba)

            # store oof for logging
            oof_preds[val_idx] = val_proba

        # average test fold predictions
        meta_test[:, m_idx] = np.mean(test_fold_preds, axis=0)

        # Train model on full train and evaluate quickly
        trained_full = train_func(X_train_df, y_train_ser, random_state=42)["model"]
        if hasattr(trained_full, "predict"):
            pred = trained_full.predict(X_final_df)
            try:
                print(f"  Single-model ({name}) on final test F1: {f1_score(y_final_ser, pred):.4f}, Acc: {accuracy_score(y_final_ser, pred):.4f}")
            except Exception:
                pass

    # -------------------------------
    # Meta-learner
    # -------------------------------
    print("\nTraining meta-learner (LogisticRegression) on out-of-fold predictions...")
    meta_model = LogisticRegression(max_iter=500, random_state=42)
    meta_model.fit(meta_features, y_train_ser)

    ensemble_proba = meta_model.predict_proba(meta_test)[:, 1]
    ensemble_pred  = (ensemble_proba >= 0.5).astype(int)

    print("\n--- Final Ensemble Evaluation ---")
    print("Accuracy :", accuracy_score(y_final_ser, ensemble_pred))
    print("F1 Score :", f1_score(y_final_ser, ensemble_pred))
    print("Classification report:\n", classification_report(y_final_ser, ensemble_pred))

    # -------------------------------
    # 4. SHAP Analysis
    # -------------------------------
    print("\n=== SHAP Feature Importance ===")
    shap_values_dict = {}
    trained_models = {}

    for name, train_func in base_models.items():
        print(f"\nTraining {name} on full training set for SHAP...")
        res = train_func(X_train_df, y_train_ser, random_state=42)
        model = res["model"]
        trained_models[name] = model
        if name in ["RandomForest", "XGBoost"]:
            # TreeExplainer will produce shap_values: array or list for classes
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_train_df)
            # For binary classification scikit-learn sometimes returns list [neg, pos]
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]  # positive class
            # shap_vals shape: (n_samples, n_features)
        elif name == "Ridge":
            sample_size = min(300, len(X_train_df))
            idx = np.random.choice(len(X_train_df), size=sample_size, replace=False)
            X_sample = X_train_df.iloc[idx]
            # predict_fn must return probability for both classes for KernelExplainer
            def predict_fn(x_array):
                # ensure DataFrame if needed
                try:
                    return model.predict_proba(pd.DataFrame(x_array, columns=X_train_df.columns))
                except Exception:
                    return model.predict_proba(x_array)
            explainer = shap.KernelExplainer(predict_fn, shap.kmeans(X_sample, 10))
            shap_vals = explainer.shap_values(X_sample, nsamples=200)
            # shap_vals is list [neg, pos] often
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            # convert to full-length DataFrame index mapping by writing to abs later
            # store columns used
            X_for_df = X_sample
        elif name == "GaussianProcess":
            # KernelExplainer on a subset (GP is slow)
            sample_size = min(100, len(X_train_df))
            idx = np.random.choice(len(X_train_df), size=sample_size, replace=False)
            X_sample = X_train_df.iloc[idx]
            def predict_fn(x_array):
                try:
                    return model.predict_proba(pd.DataFrame(x_array, columns=X_train_df.columns))
                except Exception:
                    return model.predict_proba(x_array)
            explainer = shap.KernelExplainer(predict_fn, shap.kmeans(X_sample, 10))
            shap_vals = explainer.shap_values(X_sample, nsamples=200)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            X_for_df = X_sample
        else:
            raise ValueError(f"Unknown model name in SHAP loop: {name}")

        shap_vals = np.array(shap_vals)
        if shap_vals.ndim == 3:
            # sometimes shap returns (n_samples, n_features, classes) — handle by taking positive class
            shap_vals = shap_vals[:,:,1]

        # Convert to DataFrame of absolute SHAP
        if name in ["RandomForest", "XGBoost"]:
            abs_shap_df = pd.DataFrame(np.abs(shap_vals), columns=X_train_df.columns)
        else:
            abs_shap_df = pd.DataFrame(np.abs(shap_vals), columns=X_for_df.columns)

        shap_values_dict[name] = abs_shap_df
        print(f"  -> computed SHAP for {name}, shape {abs_shap_df.shape}")

    print("\nCombining SHAP importances across models...")

    model_means = {}
    for name, df_abs in shap_values_dict.items():
        # compute mean across samples for that model
        model_means[name] = df_abs.mean()

    # Create DataFrame where rows = models, columns = features (missing features set to 0)
    all_features = sorted(set().union(*[m.index.tolist() for m in model_means.values()]))
    model_means_df = pd.DataFrame(index=model_means.keys(), columns=all_features).fillna(0.0)
    for name, series in model_means.items():
        for feat, val in series.items():
            model_means_df.loc[name, feat] = val

    # aggregate across models (mean)
    agg_mean = model_means_df.mean(axis=0).sort_values(ascending=False)

    top_n = 30
    top_features = agg_mean.head(top_n)

    # plot bar chart
    plt.figure(figsize=(10, max(6, top_n * 0.25)))
    top_features[::-1].plot(kind="barh")  # descending -> horizontal bar
    plt.xlabel("Mean |SHAP value| (averaged across models)")
    plt.title(f"Top {top_n} features by aggregated |SHAP|")
    plt.tight_layout()
    plt.show()

    print("\n Aggregated SHAP bar plot displayed.\n")

    plt.savefig("shap_aggregated_top_features.png", dpi=200)
    print("Saved plot to shap_aggregated_top_features.png")

    print("Pipeline complete.")



    def plot_temporal_shap(shap_values_dict, variables=("Rainfall", "Snowmelt", "Temp", "Humidity")):
        """
        Plot temporal SHAP importance for each variable family.
        shap_values_dict: dict of {model_name: abs_shap_df}
        variables: list of variable prefixes to analyze
        """

        model_means = []
        for model_name, df_abs in shap_values_dict.items():
            model_means.append(df_abs.mean(axis=0))
        mean_importance = pd.concat(model_means, axis=1).mean(axis=1)  # average across models

     
        plt.figure(figsize=(10, 6))
        for var in variables:
            pattern = re.compile(rf"^{var}_(?:-(\d+)|0)_days$")
            lag_importance = {}
            for col, val in mean_importance.items():
                m = pattern.match(col)
                if m:
                    lag = 0 if m.group(1) is None else int(m.group(1))
                    lag_importance[lag] = val
            if lag_importance:
                lags_sorted = sorted(lag_importance.keys())
                vals_sorted = [lag_importance[l] for l in lags_sorted]
                plt.plot([-lag for lag in lags_sorted], vals_sorted, marker="o", label=var)

        plt.xlabel("Days before flood (negative = earlier)")
        plt.ylabel("Mean |SHAP| value (importance)")
        plt.title("Temporal evolution of feature importance before flood events")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

# Call after SHAP aggregation
    plot_temporal_shap(shap_values_dict)


if __name__ == "__main__":
    main()
