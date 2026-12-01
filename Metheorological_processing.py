import ee
import math
import datetime
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import pickle
import os

from Get_Data.Weather import get_weather_data
import Get_Data.Snow as get_snow_data
from Get_Data.topography import get_topographic_features
from config import OPENMETEO_API_KEY

import shapely.geometry as sg
# Initialize Earth Engine
ee.Initialize(project="utopian-caldron-419513")

api_stats = {"api_calls": 0, "cache_hits": 0}


# --- Open-Meteo API limits ---
MAX_CALLS_PER_MIN = 600  # limit per minute
MIN_DELAY = 60 / MAX_CALLS_PER_MIN  # minimum delay between requests in seconds
MAX_DAILY_CALLS = 500_000
# --- Persistent Cache ---
CACHE_FILE = "api_cache4.pkl"

# Load cache on startup
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "rb") as f:
        api_cache = pickle.load(f)
else:
    api_cache = {}

def save_cache():
    """Save cache to disk."""
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(api_cache, f)
def make_cache_key(func, *args, **kwargs):
    args_h = tuple(make_hashable(a) for a in args)
    kwargs_h = tuple(sorted((k, make_hashable(v)) for k, v in kwargs.items()))
    return (func.__name__, args_h, kwargs_h)



def rate_limited_request(func, *args, **kwargs):
    cache_key = make_cache_key(func, *args, **kwargs)
    
    # Return cached result if exists
    if cache_key in api_cache:
        api_stats["cache_hits"] += 1
        return api_cache[cache_key]

    # Enforce daily limit
    if api_stats["api_calls"] >= MAX_DAILY_CALLS:
        print(f"❌ Daily API limit of {MAX_DAILY_CALLS} reached. Skipping request.")
        return None

    # Regular retry logic
    max_retries = 5
    delay = MIN_DELAY
    for attempt in range(max_retries):
        try:
            result = func(*args, **kwargs)
            api_cache[cache_key] = result
            api_stats["api_calls"] += 1
            return result
        except requests.exceptions.RequestException as e:
            print(f"⚠️ API request failed: {e}, retrying in {delay:.2f} sec...")
            time.sleep(delay)
            delay *= 2

    return None


# -------------------
# Sampling points in polygon
# -------------------

def sample_points_in_polygon(polygon, spacing_km=20):
    spacing_deg = spacing_km / 111.32
    bounds = polygon.bounds().getInfo()["coordinates"][0]
    lons = [p[0] for p in bounds]
    lats = [p[1] for p in bounds]
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)

    # Convert EE polygon to Shapely
    poly_coords = polygon.getInfo()["coordinates"][0]
    shapely_poly = sg.Polygon(poly_coords)

    points = []
    lat = min_lat
    while lat <= max_lat:
        lon = min_lon
        while lon <= max_lon:
            if shapely_poly.contains(sg.Point(lon, lat)):
                points.append((lat, lon))
            lon += spacing_deg
        lat += spacing_deg
    return points


# -------------------
# Snow pre-check
# -------------------
def should_fetch_snow_data(lat, lon, start_date_str, end_date_str):
    """
    Checks first and last day snow depth to decide if fetching intermediate days is necessary.
    """
    first_snow = rate_limited_request(get_snow_data.get_snow_data, lat, lon, start_date_str, start_date_str)
    last_snow = rate_limited_request(get_snow_data.get_snow_data, lat, lon, end_date_str, end_date_str)

    if first_snow is None or last_snow is None:
        return True  # fallback to fetching all days if API fails

    first_depth = first_snow["hourly"]["snow_depth"][0] * 1000
    last_depth = last_snow["hourly"]["snow_depth"][0] * 1000

    return first_depth > 0 or last_depth > 0

# -------------------
# Fetch single point data
# -------------------
def fetch_point_data(lat, lon, date_str, yesterday_str):
    try:
        weather_data = rate_limited_request(
            get_weather_data,
            lat,
            lon,
            date_str,
            date_str,
            daily_variables=["precipitation_sum"],
            hourly_variables=["temperature_2m", "relative_humidity_2m"]
        )

        snow_data_yesterday = rate_limited_request(get_snow_data.get_snow_data, lat, lon, yesterday_str, yesterday_str)
        snow_data_today = rate_limited_request(get_snow_data.get_snow_data, lat, lon, date_str, date_str)

        if not weather_data or not snow_data_yesterday or not snow_data_today:
            return None

        precip = weather_data["daily"]["precipitation_sum"][0]
        snow_depth_yesterday = snow_data_yesterday["hourly"]["snow_depth"][0] * 1000
        snow_depth_today = snow_data_today["hourly"]["snow_depth"][0] * 1000

        temps = weather_data["hourly"]["temperature_2m"]
        hums = weather_data["hourly"]["relative_humidity_2m"]

        avg_temp_point = sum(temps) / len(temps)
        avg_humidity_point = sum(hums) / len(hums)

        return precip, snow_depth_yesterday, snow_depth_today, avg_temp_point, avg_humidity_point

    except Exception as e:
        print(f"⚠️ Skipping point ({lat}, {lon}) on {date_str} due to error: {e}")
        return None

# -------------------
# Main analysis
# -------------------
def analyze_basin_hydrology(basin_polygon, start_date_str, end_date_str, spacing_km=20, max_workers=8, basin_area_m2=None):
    """
    Calculates daily hydrological stats (rainfall, snowmelt, temp, humidity) for a given basin.
    Optionally, provide basin_area_m2 (from topographical data) to scale rainfall/snowmelt volumes.
    """
    start_time_total = time.time()

    start_date = datetime.datetime.strptime(start_date_str, "%Y-%m-%d").date()
    end_date = datetime.datetime.strptime(end_date_str, "%Y-%m-%d").date()
    delta = end_date - start_date
    all_daily_stats = []

    print("⏳ Sampling points...")
    t0 = time.time()
    points = sample_points_in_polygon(basin_polygon, spacing_km=spacing_km)
    print(f"✅ Sampled {len(points)} points in {time.time() - t0:.2f} sec")

    if not points:
        raise ValueError("No sample points found in basin polygon.")

    # Use provided basin area if available, else calculate from EE polygon
    if basin_area_m2 is None:
        area_m2 = basin_polygon.area().getInfo()
    else:
        area_m2 = basin_area_m2

    # Pre-check snow necessity
    points_to_fetch = []
    for lat, lon in points:
        if should_fetch_snow_data(lat, lon, start_date_str, end_date_str):
            points_to_fetch.append((lat, lon))
    if not points_to_fetch:
        points_to_fetch = points  # still fetch weather, skip snow

    for i in range(delta.days + 1):
        day_start = time.time()
        date = start_date + datetime.timedelta(days=i)
        date_str = str(date)
        yesterday_str = str(date - datetime.timedelta(days=1))

        print(f"\n📅 Processing {date_str}...")

        # Parallel fetch for all points
        t_fetch = time.time()
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_point = {
                executor.submit(fetch_point_data, lat, lon, date_str, yesterday_str): (lat, lon)
                for lat, lon in points_to_fetch
            }
            for future in as_completed(future_to_point):
                res = future.result()
                if res:
                    results.append(res)
        fetch_time = time.time() - t_fetch

        if not results:
            print(f"   ⚠️ No valid data for {date_str}. Skipping day.")
            continue

        # Vectorized aggregation
        results = np.array(results)
        avg_precip_mm = np.mean(results[:, 0])
        avg_snow_depth_mm_yesterday = np.mean(results[:, 1])
        avg_snow_depth_mm_today = np.mean(results[:, 2])
        avg_temp = np.mean(results[:, 3])
        avg_humidity = np.mean(results[:, 4])

        # Hydrological calculations using provided basin area
        rainfall_volume_m3 = (avg_precip_mm / 1000) * area_m2
        snow_water_equivalent_m3_yesterday = (avg_snow_depth_mm_yesterday / 1000) * area_m2 * 0.2
        snow_water_equivalent_m3_today = (avg_snow_depth_mm_today / 1000) * area_m2 * 0.2
        snowfall_m3 = (avg_precip_mm / 1000) * area_m2 * 0.1 if avg_temp <= 0 else 0
        snowmelt_volume_m3 = max(
            0, (snow_water_equivalent_m3_yesterday + snowfall_m3) - snow_water_equivalent_m3_today
        )

        daily_stats = {
            "date": date_str,
            "rainfall_volume_m3": rainfall_volume_m3,
            "snowmelt_volume_m3": snowmelt_volume_m3,
            "avg_temp_celsius": avg_temp,
            "avg_humidity_percent": avg_humidity,
        }
        all_daily_stats.append(daily_stats)
        save_cache()

    print(f"\n⏳ TOTAL runtime: {time.time() - start_time_total:.2f} sec")
    return all_daily_stats

def make_hashable(obj):
    """Recursively convert unhashable types (list, dict, set) into hashable ones."""
    if isinstance(obj, (list, tuple)):
        return tuple(make_hashable(e) for e in obj)
    if isinstance(obj, dict):
        return tuple(sorted((k, make_hashable(v)) for k, v in obj.items()))
    if isinstance(obj, set):
        return tuple(sorted(make_hashable(e) for e in obj))
    return obj


# -------------------
# Main
# -------------------
if __name__ == "__main__":
    my_basin = ee.Geometry.Polygon(
        [[[-115.1, 50.8], [-114.9, 50.8], [-114.9, 51.0], [-115.1, 51.0], [-115.1, 50.8]]]
    )
    my_start_date = "2023-05-14"
    my_end_date = "2023-05-15"
    my_spacing_km = 5


    print("Analyzing hydrological data...")
    try:
        results = analyze_basin_hydrology(my_basin, my_start_date, my_end_date, my_spacing_km, max_workers=10)
        for day_data in results:
            print(day_data)
    except Exception as e:
        print(f"An error occurred during analysis: {e}")

        
    finally:
        save_cache()   
        
        print("\n📊 API Usage Stats")
        print(f"   Retrieved from API : {api_stats['api_calls']}")
        print(f"   Retrieved from Cache: {api_stats['cache_hits']}")
        print(f"   Total requests handled: {api_stats['api_calls'] + api_stats['cache_hits']}")
