import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from regression_models.Rolling_Window import generate_rolling_window
from regression_models.Random_Forest import train_rf_regressor
from regression_models.Ridge import train_ridge_regressor
from regression_models.GPR import train_gpr_regressor
from regression_models.XGBoost import train_xgb_regressor

from sklearn.preprocessing import StandardScaler

# --- Load data ---
daily = pd.read_csv("features/features_daily.csv")
static = pd.read_csv("features/features_static.csv")

# --- Generate rolling window features ---
dynamic_vars = ["Rainfall","Snowmelt","Temp","Humidity"]
X, y = generate_rolling_window(daily, static, dynamic_vars, window_size=15)

# --- Handle missing values ---
X = X.fillna(0)

# --- Scale features ---
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# --- Train regressors ---
models = {
    "Random Forest": train_rf_regressor,
    "Ridge": train_ridge_regressor,
    "Gaussian Process": train_gpr_regressor,
    "XGBoost": train_xgb_regressor
}

results_dict = {}
for name, func in models.items():
    print(f"\n=== Training {name} ===")
    results = func(X_scaled, y, test_size=0.2, random_state=42)
    results_dict[name] = results

# --- Display metrics ---
metrics_df = pd.DataFrame([
    {"Model": name, "R2": res["r2"], "RMSE": res["rmse"], "MAE": res["mae"]}
    for name, res in results_dict.items()
])

print(metrics_df)

# --- Plot ---
fig, ax = plt.subplots(figsize=(8,5))
metrics_df.set_index("Model")[["R2","RMSE","MAE"]].plot(kind="bar", ax=ax)
ax.set_ylabel("Metric Value")
ax.set_title("Regression Performance on Discharge Prediction")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
