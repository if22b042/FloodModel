import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from models.Random_Forest import train_rf_classifier
from models.Ridge import train_ridge_classifier
from models.GPC import train_gpc_classifier
from models.XGBoost import train_xgb_classifier

from models.RollingWindow import generate_rolling_window

# -------------------------------
# 1. Configurations
# -------------------------------
forecast_horizons = list(range(-14, 1))  # Day -14 to 0
dynamic_vars = ["Rainfall", "Snowmelt", "Temp", "Humidity"]
window_sizes = [0, 1, 3, 7, 10, 15]

base_models = {
    "RandomForest": train_rf_classifier,
    "Ridge": train_ridge_classifier,
    "XGBoost": train_xgb_classifier,
    "GaussianProcess": train_gpc_classifier,
}

# -------------------------------
# 2. Load Data
# -------------------------------
daily = pd.read_csv("features/features_daily_correct.csv")
static = pd.read_csv("features/features_static_correct.csv")
static = static.drop(columns=["Target", "Longitude"])

# -------------------------------
# 3. Rolling Window Training Loop
# -------------------------------
shap_records = []

for h in forecast_horizons:
    print(f"\n=== Forecast Horizon {h} ===")

    daily["Target"] = daily["Target"].shift(-h)
    X, y = generate_rolling_window(daily, static, dynamic_vars, window_sizes=window_sizes)

    X = X.fillna(0).drop(columns=["Date"])
    y = y.fillna(0).astype(int)

    # Filter only meteorological features (dynamic + rolling)
    pattern = '|'.join(dynamic_vars)
    meteo_features = [col for col in X.columns if re.search(pattern, col)]

    X_meteo = X[meteo_features]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_meteo), columns=X_meteo.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    test_preds = []

    for name, train_func in base_models.items():
        print(f"Training {name}...")

        res = train_func(X_train, y_train, test_size=0.01, random_state=42, n_trials=5)
        model = res["model"]

        # Predict probability
        probs = model.predict_proba(X_test)[:, 1]
        test_preds.append(probs)

        # SHAP
        if name in ["RandomForest", "XGBoost"]:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_test)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
        elif name == "Ridge":
            explainer = shap.LinearExplainer(model, X_train, feature_perturbation="interventional")
            shap_vals = explainer.shap_values(X_test)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
        elif name == "GaussianProcess":
            print("  (GPC SHAP - using KernelExplainer with 50 samples)")
            sample_idx = np.random.choice(len(X_train), size=50, replace=False)
            X_sample = X_train.iloc[sample_idx]

            def predict_fn(X_array):
                return model.predict_proba(X_array)

            explainer = shap.KernelExplainer(predict_fn, X_sample)
            shap_vals = explainer.shap_values(X_test.iloc[:50], nsamples=100)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            X_test = X_test.iloc[:50]  # adjust to match SHAP shape
        else:
            continue

        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

        abs_shap = pd.DataFrame(np.abs(shap_vals), columns=X_test.columns)
        shap_mean = abs_shap.mean(axis=0).reset_index()
        shap_mean.columns = ["Feature", "SHAP"]
        shap_mean["Model"] = name
        shap_mean["Horizon"] = h
        shap_records.append(shap_mean)

    # Ensemble voting
    ensemble_proba = np.mean(test_preds, axis=0)
    ensemble_pred = (ensemble_proba >= 0.5).astype(int)

    acc = accuracy_score(y_test, ensemble_pred)
    f1 = f1_score(y_test, ensemble_pred)
    print(f"Voting Ensemble - Accuracy: {acc:.3f}, F1: {f1:.3f}")

# -------------------------------
# 4. SHAP Temporal Plot
# -------------------------------
df_shap_all = pd.concat(shap_records)

# Aggregate across models
df_shap_agg = df_shap_all.groupby(["Feature", "Horizon"]).agg(
    mean_shap=("SHAP", "mean")
).reset_index()

# Pivot to wide format
pivot_df = df_shap_agg.pivot(index="Horizon", columns="Feature", values="mean_shap").sort_index()

# Plot top N meteorological features
top_n = 5
top_features = pivot_df.mean().sort_values(ascending=False).head(top_n).index

plt.figure(figsize=(12, 6))
for feature in top_features:
    plt.plot(pivot_df.index, pivot_df[feature], label=feature)

plt.axvline(0, color='k', linestyle='--', alpha=0.5)
plt.title("Temporal Evolution of Meteorological Feature Importance (SHAP)")
plt.xlabel("Forecast Horizon (Days before event)")
plt.ylabel("Mean Absolute SHAP Value")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"\n✅ Temporal SHAP plot generated for top {top_n} meteorological features.")
