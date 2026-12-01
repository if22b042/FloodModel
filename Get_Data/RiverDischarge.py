import pandas as pd
import numpy as np
from Get_Data.Weather import get_weather_data
from shapely.geometry import Polygon
import datetime

from config import OPENMETEO_API_KEY 
# --- Simulated discharge fetch ---
# --- Fetch discharge with optional retries ---
def get_discharge(lat, lon, date_str, retries=3, api_key=OPENMETEO_API_KEY):
    import requests
    base_url = "https://flood-api.open-meteo.com/v1/flood"
    date_dt = pd.to_datetime(date_str)
    params = {
        'latitude': lat,
        'longitude': lon,
        'daily': 'river_discharge',
        'start_date': date_dt.strftime("%Y-%m-%d"),
        'end_date': date_dt.strftime("%Y-%m-%d"),
        'apikey': api_key
    }
    for attempt in range(retries):
        try:
            resp = requests.get(base_url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            if "daily" in data and "river_discharge" in data["daily"]:
                return data["daily"]["river_discharge"][0]
        except Exception as e:
            print(f"⚠️ Attempt {attempt+1} failed for {lat},{lon}: {e}")
    return None

# --- Compute basin features with nearest-point fallback ---
def compute_basin_features(polygon, flood_date, api_key=None, max_search_km=5):
    flood_dt = pd.to_datetime(flood_date)
    start_dt = flood_dt - pd.DateOffset(years=1)
    dates = pd.date_range(start_dt, flood_dt, freq="D")

    # --- Get centroid coordinates ---
    centroid_coords = polygon.centroid().getInfo()['coordinates']
    lon, lat = centroid_coords

    # --- Prepare list of points to try (centroid + small grid around it) ---
    spacing_deg = 0.01  # ~1 km
    search_points = [(lat, lon)]
    for dx in [-spacing_deg, 0, spacing_deg]:
        for dy in [-spacing_deg, 0, spacing_deg]:
            if dx != 0 or dy != 0:
                search_points.append((lat + dx, lon + dy))

    # --- Fetch discharge for each day, trying nearest points if needed ---
    discharge_values = []
    for d in dates:
        val = None
        for try_lat, try_lon in search_points:
            val = get_discharge(try_lat, try_lon, d.strftime("%Y-%m-%d"))
            if val is not None:
                break
        if val is None:
            print(f"⚠️ No discharge found for {d} at any nearby point. Setting to 0.")
            val = 0
            break
        discharge_values.append(val)
    Q = pd.Series(discharge_values, index=dates)

    # --- Fetch precipitation at centroid ---
    weather_data = get_weather_data(
        lat, lon,
        start_dt.strftime("%Y-%m-%d"),
        flood_dt.strftime("%Y-%m-%d"),
        daily_variables=["precipitation_sum"],
        hourly_variables=None,
        api_key=api_key
    )
    if weather_data and "daily" in weather_data:
        precip_series = pd.Series(weather_data["daily"]["precipitation_sum"], index=dates)
    else:
        precip_series = pd.Series(0, index=dates)

    # --- Compute features (elasticity, adaptive thresholds, baseflow index, etc.) ---
    annual_precip = precip_series.sum()
    annual_discharge = Q.sum()
    Q_mean = Q.mean()
    P_mean = precip_series.mean()
    epsilons = []

    for q, p in zip(Q, precip_series):
        if P_mean != 0 and q is not None and p is not None:
            eps = ((q - Q_mean) / Q_mean) / ((p - P_mean) / P_mean) if P_mean != 0 else 0
            epsilons.append(eps)

    stream_elas = np.mean(epsilons) if epsilons else 0


    median_q = np.median(Q)
    mean_q = Q.mean()

    high_threshold = 5 * median_q   # high flow if discharge > 9× median
    low_threshold  = 0.3 * mean_q   # low flow if discharge < 0.2× mean
    high_q_days = Q > high_threshold
    low_q_days  = Q < low_threshold

    q_mean = Q.mean()
    Q5, Q95 = np.percentile(Q, [5, 95])
    zero_q_freq = (Q == 0).sum() / len(Q) * 100

    def event_durations(series):
        durations, count = [], 0
        for val in series:
            if val:
                count += 1
            else:
                if count > 0:
                    durations.append(count)
                    count = 0
        if count > 0:
            durations.append(count)
        return durations if durations else [0]

    high_q_dur = np.mean(event_durations(high_q_days))
    high_q_freq = high_q_days.sum()
    low_q_dur = np.mean(event_durations(low_q_days))
    low_q_freq = low_q_days.sum()

    sorted_q = np.sort(Q)
    q33, q66 = np.percentile(sorted_q, [33, 66])
    slope_fdc = (np.log(q66) - np.log(q33)) / (0.66 - 0.33) if q33 > 0 else 0

    cum_q = Q.cumsum()
    half_total = cum_q.iloc[-1] / 2
    hfd_idx = (cum_q - half_total).abs().idxmin()
    hfd_mean = hfd_idx.dayofyear

    runoff_ratio = q_mean / precip_series.mean() if precip_series.mean() != 0 else 0

    alpha = 0.925
    B = [Q.iloc[0]]
    for i in range(1, len(Q)):
        B.append(alpha * B[-1] + (1 + alpha) / 2 * (Q.iloc[i] - Q.iloc[i - 1]))
    B = np.array(B)
    baseflow_index = B.mean() / Q.mean() if Q.mean() != 0 else 0

    features = {
        "q_mean": q_mean,
        "runoff_ratio": runoff_ratio,
        "stream_elas": stream_elas,
        "slope_fdc": slope_fdc,
        "baseflow_index": baseflow_index,
        "hfd_mean": hfd_mean,
        "Q5": Q5,
        "Q95": Q95,
        "high_q_freq": high_q_freq,
        "high_q_dur": high_q_dur,
        "low_q_freq": low_q_freq,
        "low_q_dur": low_q_dur,
        "zero_q_freq": zero_q_freq
    }

    return {k: 0 if (v is None or np.isnan(v)) else v for k, v in features.items()}


# --- Example usage ---
if __name__ == "__main__":
    # Dummy EE polygon for testing
    ee.Initialize()
    my_basin = ee.Geometry.Polygon([[[-5.95,43.31],[-5.94,43.31],[-5.94,43.32],[-5.95,43.32]]])
    flood_date = "2014-12-29"

    features = compute_basin_features(my_basin, flood_date)
    print(features)