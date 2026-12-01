import requests
import pandas as pd
from shapely.geometry import Polygon, Point
import numpy as np
import os
import json
import hashlib

CACHE_DIR = "soil_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

api_calls = 0
cache_hits = 0

def _cache_filename(lat, lon, start_date, end_date, hourly_variables, daily_variables):
    key_str = f"{lat}_{lon}_{start_date}_{end_date}_{hourly_variables}_{daily_variables}"
    hash_key = hashlib.md5(key_str.encode()).hexdigest()
    return os.path.join(CACHE_DIR, f"{hash_key}.json")

def get_soil_information(lat, lon, start_date, end_date, hourly_variables=None, daily_variables=None):
    """
    Fetch soil information from Open-Meteo Archive API for a single point with caching.
    """
    global api_calls, cache_hits
    cache_file = _cache_filename(lat, lon, start_date, end_date, hourly_variables, daily_variables)
    if os.path.exists(cache_file):
        cache_hits += 1
        with open(cache_file, "r") as f:
            return json.load(f)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC"
    }
    if hourly_variables:
        params["hourly"] = hourly_variables
    if daily_variables:
        params["daily"] = daily_variables
    if not hourly_variables and not daily_variables:
        print("Error: Must request at least one of hourly_variables or daily_variables.")
        return None
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        with open(cache_file, "w") as f:
            json.dump(data, f)
        api_calls += 1
        return data
    except Exception as e:
        print(f"Error fetching soil data for ({lat}, {lon}): {e}")
        return None

def sample_points_in_polygon(polygon_coords, spacing_deg):
    polygon = Polygon([(lon, lat) for lat, lon in polygon_coords])
    minx, miny, maxx, maxy = polygon.bounds
    x_vals = np.arange(minx, maxx, spacing_deg)
    y_vals = np.arange(miny, maxy, spacing_deg)
    points = []
    for x in x_vals:
        for y in y_vals:
            pt = Point(x, y)
            if polygon.contains(pt):
                points.append((y, x))
    return points

def get_soil_info_for_polygon(polygon_coords, start_date, end_date, hourly_variables=None, daily_variables=None, spacing_deg=0.1):
    points = sample_points_in_polygon(polygon_coords, spacing_deg)
    print(f"Sampling {len(points)} points in polygon for soil data retrieval...")
    results = {}
    for lat, lon in points:
        data = get_soil_information(lat, lon, start_date, end_date, hourly_variables, daily_variables)
        if data:
            results[(lat, lon)] = data
    print(f"\n🌐 API calls: {api_calls}, 📂 Cache hits: {cache_hits}")
    return results

def main():
    basin_polygon = [
        (48.270, 16.200),
        (48.270, 16.600),
        (48.400, 16.600),
        (48.400, 16.200),
        (48.270, 16.200)
    ]
    start_date = '2023-01-01'
    end_date = '2023-01-03'
    hourly_vars = ["temperature_2m", "relative_humidity_2m", "soil_temperature_0cm", "soil_temperature_6cm", "soil_moisture_0_to_1cm"]

    basin_data = get_soil_info_for_polygon(
        basin_polygon,
        start_date,
        end_date,
        hourly_variables=hourly_vars,
        spacing_deg=0.02
    )

    for i, ((lat, lon), data) in enumerate(basin_data.items()):
        print(f"\nData for point {i+1}: ({lat}, {lon})")
        if 'hourly' in data and 'time' in data['hourly']:
            df = pd.DataFrame(data['hourly'])
            print(df.head())
        if 'daily' in data:
            daily_df = pd.DataFrame(data['daily'])
            print(daily_df)
        if i >= 1:
            break

if __name__ == '__main__':
    main()
