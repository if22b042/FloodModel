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

def random_date(start_year=1990, end_date=datetime.today()):
    """Generate a random date between start_year and end_date."""
    start_date = datetime(start_year, 1, 1)
    delta_days = (end_date - start_date).days
    return start_date + timedelta(days=random.randint(0, delta_days))

def generate_fake_floods_only(n_fake=50, output_csv="Cleaned_Data/Fake_Flood_Events.csv"):
    fake_rows = []

    # Progress bar
    pbar = tqdm(total=n_fake, desc="Generating fake floods")

    attempts = 0
    while len(fake_rows) < n_fake:
        attempts += 1
        lat = np.random.uniform(35.0, 70.0)
        lon = np.random.uniform(-10.0, 40.0)

        country = get_country_from_coords_google(lat, lon)
        if country in EUROPE_COUNTRIES:
            fake_rows.append({
                "date": random_date(1990).strftime("%Y-%m-%d"),
                "Latitude": lat,
                "Longitude": lon,
                "Country": "Generated",
                "Type": "Fake Flood"
            })
            pbar.update(1)

        if attempts > n_fake * 50:  # safety break
            break

    pbar.close()

    df_fake = pd.DataFrame(fake_rows)

    # Save to CSV
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df_fake.to_csv(output_csv, index=False)
    print(f"✅ Saved {len(df_fake)} fake floods to {output_csv}")
    return df_fake

if __name__ == "__main__":
    generate_fake_floods_only(n_fake=50, output_csv="Cleaned_Data/Fake_Flood_Events.csv")
