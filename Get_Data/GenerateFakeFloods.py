import os
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from tqdm import tqdm  # for progress display
import random

# --- List of European countries ---
EUROPE_COUNTRIES = {
    "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czechia", "Denmark",
    "Estonia", "Finland", "France", "Germany", "Greece", "Hungary", "Iceland",
    "Ireland", "Italy", "Latvia", "Lithuania", "Luxembourg", "Malta", "Netherlands",
    "Norway", "Poland", "Portugal", "Romania", "Slovakia", "Slovenia", "Spain",
    "Sweden", "Switzerland", "United Kingdom"
}

# --- Google Maps API Key: set the GOOGLE_MAPS_API_KEY environment variable ---
GOOGLE_MAPS_API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")

def get_country_from_coords_google(lat, lon, max_retries=3):
    """Reverse geocode coords to country using Google Maps API."""
    url = "https://maps.googleapis.com/maps/api/geocode/json"
    params = {
        "latlng": f"{lat},{lon}",
        "key": GOOGLE_MAPS_API_KEY,
        "result_type": "country"
    }
    for _ in range(max_retries):
        try:
            r = requests.get(url, params=params, timeout=5)
            if r.status_code == 200:
                data = r.json()
                if "results" in data and len(data["results"]) > 0:
                    for comp in data["results"][0]["address_components"]:
                        if "country" in comp["types"]:
                            return comp["long_name"]
        except Exception:
            pass
    return None

def generate_fake_floods(input_csv="Cleaned_Data/Cleaned_Data.csv"):
    # --- Relative path handling ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_csv_path = os.path.join(script_dir, input_csv)

    df_real = pd.read_csv(input_csv_path, parse_dates=["date"])
    if df_real.empty:
        raise ValueError("No real floods found in the input file!")

    N_fake = len(df_real)
    min_date, max_date = df_real["date"].min(), df_real["date"].max()

    fake_rows = []
    attempts = 0

    # Progress bar
    pbar = tqdm(total=N_fake, desc="Generating fake floods")

    while len(fake_rows) < N_fake:
        attempts += 1
        lat = np.random.uniform(35.0, 70.0)
        lon = np.random.uniform(-10.0, 40.0)

        country = get_country_from_coords_google(lat, lon)
        if country in EUROPE_COUNTRIES:
            fake_rows.append({
                "date": min_date + timedelta(days=random.randint(0, (max_date - min_date).days)),
                "Latitude": lat,
                "Longitude": lon,
                "Country": "Generated",
                "Type": "Fake Flood"
            })
            pbar.update(1)

        if attempts > N_fake * 20:  # safety break
            break

    pbar.close()

    df_real["Type"] = "Real Flood"

    combined = pd.concat([df_real, pd.DataFrame(fake_rows)], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    output_dir = os.path.join(script_dir, "Cleaned_Data")
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, "Combined_Flood_Events_new.csv")
    combined.to_csv(output_csv, index=False)
    print(f"✅ Saved dataset with {len(combined)} rows to {output_csv}")
    return combined

if __name__ == "__main__":
    generate_fake_floods("Cleaned_Data/Cleaned_Data.csv")
