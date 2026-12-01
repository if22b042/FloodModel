import pandas as pd

def generate_rolling_window(daily, static, dynamic_vars, window_size=15):
    """
    Generate rolling window features for regression.
    Target is Discharge_0_days (continuous).
    """
    data = []
    targets = []

    for _, row in daily.iterrows():
        features = {}
        for var in dynamic_vars:
            for lag in range(window_size, -1, -1):
                col = f"{var}_-{lag}_days" if lag > 0 else f"{var}_0_days"
                if col in daily.columns:
                    features[f"{var}_{lag}d"] = row[col]

        # merge with static features
        lat, lon = row["Latitude"], row["Longitude"]
        static_row = static[(static["Latitude"]==lat) & (static["Longitude"]==lon)]
        if not static_row.empty:
            for col in static.columns:
                if col not in ["Latitude","Longitude","geometry"]:
                    features[col] = static_row.iloc[0][col]

        data.append(features)
        # Regression target
        targets.append(row["Discharge_0_days"])

    X = pd.DataFrame(data)
    y = pd.Series(targets, name="Discharge")
    return X, y
