# run_all_models.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from models.RollingWindow import generate_rolling_window
from models.Random_Forest import train_rf_classifier
from models.Ridge import train_ridge_classifier
from models.GPC import train_gpc_classifier
from models.XGBoost import train_xgb_classifier
from sklearn.metrics import f1_score

from sklearn.preprocessing import StandardScaler

# --- 1. Load data ---
daily = pd.read_csv("features/features_daily_correct.csv")
static = pd.read_csv("features/features_static_correct.csv")

y = daily['Target']
static = static.drop(columns=['Target'])

# --- 2. Generate rolling window features ---
dynamic_vars = ["Rainfall","Snowmelt","Temp","Humidity"]
window_sizes = [1,3,7,15]  # multiple rolling windows

X, y = generate_rolling_window(daily, static, dynamic_vars, window_sizes=window_sizes)
X = X.drop(columns=['Date'])
# --- 3. Handle missing values ---
X = X.fillna(0)



# --- 5. Scale features ---
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# --- 6. Train classifiers ---
models = {
    "Random Forest": train_rf_classifier,
    "Ridge ": train_ridge_classifier,
    "Gaussian Process": train_gpc_classifier,
    "XGBoost": train_xgb_classifier
}

results_dict = {}
for name, func in models.items():
    print(f"\n=== Training {name} ===")
    results = func(
        X_scaled, y,
        test_size=0.2,
        random_state=42
    )
    print(results['f1'])
    results_dict[name] = results

# --- 7. Display metrics ---
metrics_df = pd.DataFrame({
    "Model": [],
    "F1": [],
    "Accuracy": []
})

for name, res in results_dict.items():
    metrics_df = pd.concat([metrics_df, pd.DataFrame({
        "Model": [name],
        "F1": [res["f1"]],
        "Accuracy": [res["accuracy"]]
    })], ignore_index=True)

# --- 11. Plot Optuna F1 evolution per trial ---
plt.figure(figsize=(10,6))

for name, res in results_dict.items():
    trial_scores = res.get("trial_scores", [])
    if trial_scores:  # avoid errors if missing
        f1_vals = [ts["score"] for ts in trial_scores]
        plt.plot(range(1, len(f1_vals)+1), f1_vals, marker="o", label=name)

plt.xlabel("Trial Number")
plt.ylabel("F1 Score")
plt.title("Hyperparameter Search Evolution (F1 per Trial)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()

# --- 8. Plot F1 and Accuracy ---

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score 

model_names = []
f1_1, acc_overall = [], []  # Removed f1_0 list

for name, res in results_dict.items():
    y_true, y_pred = res["y_test"], res["y_pred"]
    # Calculate F1 scores for both classes (0 and 1)
    f1_scores = f1_score(y_true, y_pred, average=None, labels=[0,1])
    # f1_0.append(f1_scores[0]) # REMOVED: No longer appending F1 for class 0
    f1_1.append(f1_scores[1])
    acc_overall.append(res["accuracy"])
    model_names.append(name)

x = np.arange(len(model_names))
width = 0.35  # Increased width since we only have two bars

fig, ax = plt.subplots(figsize=(10,5))
# ax.bar(x - width, f1_0, width, label="F1 class 0") # REMOVED: Bar for F1 class 0
ax.bar(x - width/2, f1_1, width, label="F1 class 1") # Adjusted x-coordinate
ax.bar(x + width/2, acc_overall, width, label="Overall Accuracy") # Adjusted x-coordinate

# Add horizontal dotted line at y=0.5
ax.axhline(y=0.5, color='red', linestyle='--', linewidth=1, label="0.5 Threshold")

ax.axhline(y=0.8, color='green', linestyle='--', linewidth=1, label="0.8 Threshold")

ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=30)
ax.set_ylabel("Score")
ax.set_ylim(0,1)
ax.set_title("Flood Prediction Metrics per Model")
ax.legend()
plt.tight_layout()
plt.show()
# --- 9. Plot confusion matrices ---
for name, res in results_dict.items():
    cm = res["confusion_matrix"]
    plt.figure(figsize=(4,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()

# --- 10. Feature importance for tree-based models ---
for name in ["Random Forest","XGBoost"]:
    if name in results_dict:
        res = results_dict[name]
        importances = getattr(res["model"], "feature_importances_", None)
        if importances is not None:
            fi_df = pd.DataFrame({
                "Feature": res["features"],
                "Importance": importances
            }).sort_values("Importance", ascending=False).head(20)
            plt.figure(figsize=(6,8))
            sns.barplot(x="Importance", y="Feature", data=fi_df)
            plt.title(f"Top 20 Feature Importances: {name}")
            plt.tight_layout()
            plt.show()

print("\nAll models trained and results displayed.")
