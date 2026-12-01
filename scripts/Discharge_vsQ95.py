import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load features
daily = pd.read_csv("features/features_daily.csv")
static = pd.read_csv("features/features_static.csv")

# Merge Q95 and q_mean from static into daily
df = pd.merge(
    daily,
    static[["Longitude", "Latitude", "Q95", "q_mean"]],
    on=["Longitude", "Latitude"],
    how="left"
)

# Filter only positive flood events
floods = df[df["Target"] == 1].copy()

# Define the day range to check (e.g., -15 to 0)
days = list(range(-15, 1))

percent_peak_list = []
avg_precip_list = []
discharge_mean = {}

for d in days:
    discharge_col = f"Discharge_{d}_days"
    rainfall_col = f"Rainfall_{d}_days"
    snow_col = f"Snowmelt_{d}_days"

    if discharge_col not in floods.columns:
        continue

    # Percentage of events where discharge >= Q95
    peak_match = floods[discharge_col] >= floods["Q95"]
    percent_peak = 100 * peak_match.sum() / len(floods)
    percent_peak_list.append(percent_peak)

    # Average water entering the system (rainfall + snowmelt)
    avg_precip = floods[[rainfall_col, snow_col]].sum(axis=1).mean()
    avg_precip_list.append(avg_precip)

    # Compute mean discharge relative to q_mean
    rel_discharge = floods[discharge_col] / floods["q_mean"]
    discharge_mean[d] = rel_discharge.mean()

# Plotting
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# Top plot: Percent above Q95 and avg precipitation
ax1.plot(days[:len(percent_peak_list)], percent_peak_list, color='b', marker='o', label='Percent Discharge ≥ Q95')
ax1.plot(days[:len(avg_precip_list)], avg_precip_list, color='g', marker='x', label='Average Precipitation + Snowmelt')
ax1.set_ylabel('Percent / Volume', color='b')
ax1.tick_params(axis='y', labelcolor='b')
ax1.invert_xaxis()
ax1.set_title('Floods: Discharge vs Q95 and Average Precipitation')
ax1.legend()

# Bottom plot: Mean river discharge relative to q_mean
ax2.plot(list(discharge_mean.keys()), list(discharge_mean.values()), 'r-o', label='Mean Discharge / q_mean')
ax2.axhline(1, color='k', linestyle='--', label='Mean Discharge (q_mean)')
ax2.set_xlabel('Days relative to flood day')
ax2.set_ylabel('Discharge / q_mean')
ax2.set_title('Average River Discharge Relative to Mean (q_mean)')
ax2.invert_xaxis()
ax2.legend()

plt.tight_layout()
plt.show()
