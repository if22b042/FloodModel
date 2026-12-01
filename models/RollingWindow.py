import pandas as pd
import numpy as np

def generate_rolling_window(daily_df, static_df, dynamic_vars=None, window_sizes=[3,7,15], target_col="Target"):

    if dynamic_vars is None:
        dynamic_vars = ["Rainfall","Snowmelt","Temp","Humidity"]

    X_agg = pd.DataFrame(index=daily_df.index)

    for var in dynamic_vars:
        # Extract lagged columns for this variable
        lag_cols = [c for c in daily_df.columns if c.startswith(var+"_")]
        var_df = daily_df[lag_cols].fillna(0)

        # For each window size, compute aggregates
        for w in window_sizes:
            cols_sorted = sorted(var_df.columns, key=lambda x: int(x.split('_')[1].replace('days','')))
            # only take last `w` columns
            selected_cols = cols_sorted[-w:]
            window_data = var_df[selected_cols]

            # Aggregate statistics
            if (var=="Rainfall" or var=="Snowmelt"):
                X_agg[f"{var}_sum_{w}d"] = window_data.sum(axis=1)
            else:
                X_agg[f"{var}_mean_{w}d"] = window_data.mean(axis=1)
            
            X_agg[f"{var}_max_{w}d"] = window_data.max(axis=1)
            X_agg[f"{var}_min_{w}d"] = window_data.min(axis=1)
            X_agg[f"{var}_std_{w}d"] = window_data.std(axis=1)

    # Merge static features (exclude geometry if present)
    X = pd.concat([X_agg, static_df.drop(columns=["geometry"], errors="ignore").reset_index(drop=True)], axis=1)

    # Target
    y = daily_df[target_col]

    return X, y


def generate_multi_window_features(daily_df, dynamic_vars=None,
                                   windows=[3,5,7,9,12,14], target_col="Target"):
    """
    Compute rolling statistics for multiple window sizes using Date only.
    Returns X (features) and y (target).
    """
    if dynamic_vars is None:
        dynamic_vars = ["Rainfall", "Snowmelt", "Temp", "Humidity"]

    df = daily_df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")  # ensure chronological order

    for var in dynamic_vars:
        for w in windows:
            df[f"{var}_sum_{w}d"] = df[var].rolling(window=w, min_periods=1).sum()
            df[f"{var}_mean_{w}d"] = df[var].rolling(window=w, min_periods=1).mean()
            df[f"{var}_min_{w}d"] = df[var].rolling(window=w, min_periods=1).min()
            df[f"{var}_max_{w}d"] = df[var].rolling(window=w, min_periods=1).max()
            df[f"{var}_std_{w}d"] = df[var].rolling(window=w, min_periods=1).std()

    y = df[target_col] if target_col in df.columns else None
    X = df.drop(columns=[target_col], errors="ignore")
    return X, y