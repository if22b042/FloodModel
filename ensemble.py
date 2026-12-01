import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from models.RollingWindow import generate_rolling_window
from models.Random_Forest import train_rf_classifier
from models.Ridge import train_ridge_classifier
from models.GPC import train_gpc_classifier
from models.XGBoost import train_xgb_classifier
import shap
import re
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# 1. Load and prepare data 
daily = pd.read_csv("features/features_daily_correct.csv")
static = pd.read_csv("features/features_static_correct.csv")
dynamic_vars = ["Rainfall","Snowmelt","Temp","Humidity"]
window_sizes = [0,1,3,5,7,10,12,15]

static = static.drop(columns=['Target','Longitude'])

X, y = generate_rolling_window(daily, static, dynamic_vars, window_sizes=window_sizes)
X = X.fillna(0)
X = X.drop(columns=['Date'])
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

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

for m_idx, (name, train_func) in enumerate(base_models.items()):
    print(f"\n=== Out-of-fold for {name} ===")
    test_fold_preds = []  

    for train_idx, val_idx in kfold.split(X_train, y_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        res = train_func(X_tr, y_tr, test_size=0.01, random_state=42)  # 0.01 = minimal inner split
        model = res["model"]

        meta_features[val_idx, m_idx] = model.predict_proba(X_val)[:, 1]

        # also predict on final hold-out set for later averaging
        test_fold_preds.append(model.predict_proba(X_final)[:, 1])

    # average predictions across folds for final holdout
    meta_test[:, m_idx] = np.mean(test_fold_preds, axis=0)


meta_model = LogisticRegression(max_iter=500, random_state=42)
meta_model.fit(meta_features, y_train)

ensemble_proba = meta_model.predict_proba(meta_test)[:, 1]
ensemble_pred  = (ensemble_proba >= 0.5).astype(int)

print("\n--- Final Ensemble Evaluation ---")
print("Accuracy :", accuracy_score(y_final, ensemble_pred))
print("F1 Score :", f1_score(y_final, ensemble_pred))

print("\n--- Hyperparameters for Base Models ---")
for name, train_func in base_models.items():
    res = train_func(X_train, y_train, test_size=0.01, random_state=42)
    model = res["model"]
    print(f"\n{name} hyperparameters:")
    for k, v in model.get_params().items():
        print(f"  {k}: {v}")

print("\n--- Hyperparameters for Meta-Learner (Logistic Regression) ---")
for k, v in meta_model.get_params().items():
    print(f"  {k}: {v}")
print("\n=== SHAP Feature Importance Analysis ===")
shap_values_dict = {}

for name, train_func in base_models.items():
    print(f"\n=== SHAP Analysis for {name} ===")
    res = train_func(X_train, y_train, test_size=0.01, random_state=42)
    model = res["model"]

    # Determine explainer type
    if "RandomForest" in name or "XGBoost" in name:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_train)
        # For binary classification, take positive class if list returned
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    elif "Ridge" in name:
        # Use KernelExplainer for calibrated ridge
        sample_size = min(300, len(X_train))
        idx = np.random.choice(len(X_train), size=sample_size, replace=False)
        X_sample = X_train.iloc[idx]
        def predict_fn(x_array):
            return model.predict_proba(pd.DataFrame(x_array, columns=X_train.columns))
        explainer = shap.KernelExplainer(predict_fn, shap.kmeans(X_sample, 10))
        shap_values = explainer.shap_values(X_sample, nsamples=200)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    elif "GaussianProcess" in name:
        sample_size = min(100, len(X_train))
        idx = np.random.choice(len(X_train), size=sample_size, replace=False)
        X_sample = X_train.iloc[idx]
        def predict_fn(x_array):
            return model.predict_proba(pd.DataFrame(x_array, columns=X_train.columns))
        explainer = shap.KernelExplainer(predict_fn, shap.kmeans(X_sample, 10))
        shap_values = explainer.shap_values(X_sample, nsamples=200)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    else:
        raise ValueError(f"Unknown model type for SHAP: {name}")

    # Ensure shap_values is 2D and convert to absolute values
    shap_values = np.array(shap_values)
    if shap_values.ndim == 3:
        shap_values = shap_values[:,:,1]  # positive class

    # Store as DataFrame with absolute values
    if name in ["RandomForest", "XGBoost"]:
        abs_shap_df = pd.DataFrame(np.abs(shap_values), columns=X_train.columns)
    else:
        abs_shap_df = pd.DataFrame(np.abs(shap_values), columns=X_sample.columns)
    
    shap_values_dict[name] = abs_shap_df
    print(f"  -> computed SHAP for {name}, shape {abs_shap_df.shape}")

# 5. Combine Top Features 
print("\nCombining SHAP importances across models...")

# Compute mean importance per model
model_means = {}
for name, df_abs in shap_values_dict.items():
    model_means[name] = df_abs.mean()

# Create aligned DataFrame across all models
all_features = sorted(set().union(*[m.index.tolist() for m in model_means.values()]))
model_means_df = pd.DataFrame(index=model_means.keys(), columns=all_features).fillna(0.0)
for name, series in model_means.items():
    for feat, val in series.items():
        model_means_df.loc[name, feat] = val

# Aggregate across models (mean)
agg_mean = model_means_df.mean(axis=0).sort_values(ascending=False)

top_n = 100
top_features = agg_mean.head(top_n)

# Plot bar chart
plt.figure(figsize=(12, 8))
top_features[::-1].plot(kind="barh")  # reverse for descending order
plt.xlabel("Mean |SHAP value| (averaged across models)")
plt.title(f"Top {top_n} Features by Aggregated SHAP Importance")
plt.tight_layout()
plt.show()

print(f"\nTop {top_n} most important features:")
for i, (feat, val) in enumerate(top_features.items()):
    print(f"{i+1:2d}. {feat}: {val:.4f}")

# 6. Temporal Analysis of Window Sizes -----------------------------------
def plot_temporal_shap_by_window(shap_values_dict, variables=["Rainfall", "Snowmelt", "Temp", "Humidity"]):
    """
    Plot how feature importance varies by window size for each variable.
    """
    # Aggregate SHAP values across models
    model_means = []
    for model_name, df_abs in shap_values_dict.items():
        model_means.append(df_abs.mean(axis=0))
    mean_importance = pd.concat(model_means, axis=1).mean(axis=1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, var in enumerate(variables):
        ax = axes[i]
        
        # Collect importance by window size for this variable
        window_importance = {}
        
        # Pattern to match rolling window features
        for col, val in mean_importance.items():
            if col.startswith(var):
                if col == f"{var}_day0":
                    window_importance[0] = window_importance.get(0, 0) + val
                else:
                    # Extract window size from column name
                    for stat in ['sum', 'mean', 'std', 'min', 'max']:
                        pattern = f"{var}_{stat}_(\d+)d"
                        match = re.search(pattern, col)
                        if match:
                            window_size = int(match.group(1))
                            window_importance[window_size] = window_importance.get(window_size, 0) + val
                            break
        
        # Plot if we found features for this variable
        if window_importance:
            windows = sorted(window_importance.keys())
            importances = [window_importance[w] for w in windows]
            
            ax.plot(windows, importances, marker='o', linewidth=2, markersize=6)
            ax.set_xlabel('Window Size (days)')
            ax.set_ylabel('Aggregated |SHAP| Importance')
            ax.set_title(f'{var} - Importance by Window Size')
            ax.grid(True, alpha=0.3)
            ax.set_xticks(window_sizes)
    
    plt.tight_layout()
    plt.show()

def plot_feature_type_comparison(shap_values_dict, variables=["Rainfall", "Snowmelt", "Temp", "Humidity"]):
    """
    Compare different statistical features (sum, mean, std, min, max) across variables.
    """
    # Aggregate SHAP values across models
    model_means = []
    for model_name, df_abs in shap_values_dict.items():
        model_means.append(df_abs.mean(axis=0))
    mean_importance = pd.concat(model_means, axis=1).mean(axis=1)
    
    stats = ['sum', 'mean', 'std', 'min', 'max']
    stat_importance = {stat: {var: 0 for var in variables} for stat in stats}
    
    # Aggregate importance by statistic type and variable
    for col, val in mean_importance.items():
        for var in variables:
            for stat in stats:
                if f"{var}_{stat}_" in col:
                    stat_importance[stat][var] += val
    
    # Create comparison plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x = np.arange(len(variables))
    width = 0.15
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for i, stat in enumerate(stats):
        values = [stat_importance[stat][var] for var in variables]
        ax.bar(x + i * width, values, width, label=stat, color=colors[i])
    
    ax.set_xlabel('Variables')
    ax.set_ylabel('Aggregated |SHAP| Importance')
    ax.set_title('Feature Importance by Statistical Measure')
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(variables)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()

# Generate temporal analysis plots
plot_temporal_shap_by_window(shap_values_dict)
plot_feature_type_comparison(shap_values_dict)

print("\nPipeline complete with window size analysis!")

# 7. Predict on completely new data (template) --------------------------
def predict_new_data(X_new, scaler, meta_model, base_models, X_train, y_train):
    """
    Template function to predict on new data using the trained ensemble.
    X_new should be processed the same way (rolling windows + scaling).
    """
    # Scale new data with fitted scaler
    X_new_scaled = pd.DataFrame(scaler.transform(X_new), columns=X_new.columns)
    
    # Get base model predictions
    new_base_preds = []
    for name, train_func in base_models.items():
        # Retrain each base model on full training data
        res = train_func(X_train, y_train, test_size=0.01, random_state=42)
        model = res["model"]
        new_base_preds.append(model.predict_proba(X_new_scaled)[:, 1])
    
    # Stack base predictions for meta-learner
    new_meta_input = np.vstack(new_base_preds).T
    new_ensemble_pred = meta_model.predict(new_meta_input)
    new_ensemble_proba = meta_model.predict_proba(new_meta_input)[:, 1]
    
    return new_ensemble_pred, new_ensemble_proba

print("\nUse predict_new_data() function to make predictions on new data.")