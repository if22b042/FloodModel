import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr

# --- Load data ---
daily = pd.read_csv("features/features_daily.csv")
static = pd.read_csv("features/features_static.csv")

# --- Prepare features ---
windows = [1, 3, 5, 7, 15]
results = []

# Merge runoff ratio from static
daily = daily.merge(
    static[["Longitude","Latitude","runoff_ratio"]],
    on=["Longitude","Latitude"],
    how="left"
)

for w in windows:
    # rolling sum of rainfall + snowmelt
    cols_rain = [f"Rainfall_-{i}_days" for i in range(w, 0, -1)] + ["Rainfall_0_days"]
    cols_snow = [f"Snowmelt_-{i}_days" for i in range(w, 0, -1)] + ["Snowmelt_0_days"]

    daily[f"Precip_sum_{w}d"] = daily[cols_rain].sum(axis=1) + daily[cols_snow].sum(axis=1)
    daily[f"Precip_runoff_{w}d"] = daily[f"Precip_sum_{w}d"] * daily["runoff_ratio"]

    # Correlations: precipitation only
    pear, _ = pearsonr(daily[f"Precip_sum_{w}d"], daily["Discharge_0_days"])
    spear, _ = spearmanr(daily[f"Precip_sum_{w}d"], daily["Discharge_0_days"])
    results.append({"Window": w, "Feature": "Precip_sum", "Pearson": pear, "Spearman": spear})

    # Correlations: precipitation × runoff ratio
    pear, _ = pearsonr(daily[f"Precip_runoff_{w}d"], daily["Discharge_0_days"])
    spear, _ = spearmanr(daily[f"Precip_runoff_{w}d"], daily["Discharge_0_days"])
    results.append({"Window": w, "Feature": "Precip*Runoff", "Pearson": pear, "Spearman": spear})

# --- Results ---
df_results = pd.DataFrame(results)
print(df_results.pivot(index="Window", columns="Feature", values=["Pearson","Spearman"]))
