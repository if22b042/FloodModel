import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re

# Load your daily features file
daily = pd.read_csv("features/features_daily_correct.csv")

# Helper: extract lagged values for a variable
def extract_variable_trend(df, var_prefix):
    pattern = re.compile(rf"^{var_prefix}_-(\d+)_days$|^{var_prefix}_0_days$")
    var_cols, lags = [], []
    for col in df.columns:
        m = pattern.match(col)
        if m:
            lag = 0 if m.group(1) is None else int(m.group(1))
            var_cols.append(col)
            lags.append(lag)
    lagged = pd.DataFrame(df[var_cols].values, columns=lags)
    return lagged.sort_index(axis=1)

# Extract lag tables from full dataset (for normalization)
rain_all = extract_variable_trend(daily, "Rainfall")
hum_all = extract_variable_trend(daily, "Humidity")
snow_all = extract_variable_trend(daily, "Snowmelt")

# Extract lag tables only for flood events
daily_floods = daily[daily["Target"] == 1]
rain_flood = extract_variable_trend(daily_floods, "Rainfall")
hum_flood = extract_variable_trend(daily_floods, "Humidity")
snow_flood = extract_variable_trend(daily_floods, "Snowmelt")

# Define normalization function based on all targets
def normalize(series, ref_series):
    return (series - ref_series.min()) / (ref_series.max() - ref_series.min())

# Compute normalized means
rain_mean = normalize(rain_flood.mean(axis=0), rain_all.stack())
hum_mean = normalize(hum_flood.mean(axis=0), hum_all.stack())
# For snowmelt, ignore zeros
snow_nonzero_all = snow_all.replace(0, np.nan)
snow_nonzero_flood = snow_flood.replace(0, np.nan)
snow_mean = normalize(snow_nonzero_flood.mean(axis=0), snow_nonzero_all.stack())

# Plot normalized curves
plt.figure(figsize=(10, 6))
plt.plot(-rain_mean.index, rain_mean.values, marker="o", label="Rainfall (normalized)")
plt.plot(-hum_mean.index, hum_mean.values, marker="o", label="Humidity (normalized)")
plt.plot(-snow_mean.index, snow_mean.values, marker="o", label="Snowmelt (normalized, nonzero only)")

plt.xlabel("Days before flood (negative = earlier)")
plt.ylabel("Normalized value (0–1)")
plt.title("Normalized meteorological patterns before flood events (Target = 1)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show
