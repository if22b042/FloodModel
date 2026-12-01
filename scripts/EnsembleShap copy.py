# ensemble_with_shap.py
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

import shap
import matplotlib.pyplot as plt

from models.RollingWindow import generate_rolling_window
from models.Random_Forest import train_rf_classifier
from models.Ridge import train_ridge_classifier
from models.GPC import train_gpc_classifier
from models.XGBoost import train_xgb_classifier

# -------------------------------
# 1. Load and prepare data
# -------------------------------
daily = pd.read_csv("features/features_daily_correct.csv")
static = pd.read_csv("features/features_static_correct.csv")
dynamic_vars = ["Rainfall","Snowmelt","Temp","Humidity"]
window_sizes = [0,1,3,7,10,15]  # multiple rolling windows

y = daily['Target']
static = static.drop(columns=['Target'])
X, y = generate_rolling_window(daily, static, dynamic_vars, window_sizes=window_sizes)
X = X.fillna(0)

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Split off a final untouched test set
X_train, X_final, y_train, y_final = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# -------------------------------
# 2. Base models
# -------------------------------
base_models = {
    "RandomForest": train_rf_classifier,
    "Ridge": train_ridge_classifier,
    "GaussianProcess": train_gpc_classifier,
    "XGBoost": train_xgb_classifier
}

kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
meta_features = np.zeros((len(y_train), len(base_models)))
meta_test = np.zeros((len(y_final), len(base_models)))

for m_idx, (name, train_func) in enumerate(base_models.items()):
    print(f"\n=== Out-of-fold for {name} ===")
    test_fold_preds = []

    for train_idx, val_idx in kfold.split(X_train, y_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        res = train_func(X_tr, y_tr, test_size=0.01, random_state=42)
        model = res["model"]

        meta_features[val_idx, m_idx] = model.predict_proba(X_val)[:, 1]
        test_fold_preds.append(model.predict_proba(X_final)[:, 1])

    meta_test[:, m_idx] = np.mean(test_fold_preds, axis=0)

# -------------------------------
# 3. Meta-learner
# -------------------------------
meta_model = LogisticRegression(max_iter=500)
meta_model.fit(meta_features, y_train)

ensemble_proba = meta_model.predict_proba(meta_test)[:, 1]
ensemble_pred  = (ensemble_proba >= 0.5).astype(int)

print("\n--- Final Ensemble Evaluation ---")
print("Accuracy :", accuracy_score(y_final, ensemble_pred))
print("F1 Score :", f1_score(y_final, ensemble_pred))

# -------------------------------
# 4. SHAP Analysis
# -------------------------------
print("\n=== SHAP Feature Importance ===")
shap_values_dict = {}

for name, train_func in base_models.items():
    print(f"\nTraining {name} for SHAP...")
    res = train_func(X_train, y_train, test_size=0.01, random_state=42)
    model = res["model"]

    # Select explainer type
    if name in ["RandomForest", "XGBoost"]:
        explainer = shap.TreeExplainer(model)
    elif name == "Ridge":
        explainer = shap.LinearExplainer(model, X_train, feature_perturbation="interventional")
    elif name == "GaussianProcess":
        continue
    else:
        raise ValueError(f"Unknown model type: {name}")

    shap_vals = explainer.shap_values(X_train)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]  # class 1

    shap_values_dict[name] = shap_vals

# Aggregate rolling window features only
agg_shap_list = []

for name, shap_vals in shap_values_dict.items():
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    df_shap = pd.DataFrame(np.abs(shap_vals), columns=X_train.columns)

    agg_shap_list.append(df_shap)

# Combine all models for top features
shap_combined = pd.concat(agg_shap_list, axis=0)
top_features = shap_combined.mean().sort_values(ascending=False).head(30).index

plt.figure(figsize=(10,8))
shap.summary_plot(shap_combined[top_features].values,
                  pd.DataFrame(shap_combined[top_features], columns=top_features),
                  plot_type="bar", show=True)

print("\n✅ SHAP summary plot generated for top rolling window features.")
