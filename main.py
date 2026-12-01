import datetime
from Get_Data.get_data import (
    get_landcover_percentage,
    get_weather_data,
    extract_rain_features,
    get_flood_risk_from_geotiff
)

# -------------------------------
# PARAMETERS
# -------------------------------
lat = 48.2082     # Example: Vienna
lon = 16.3738
flood_risk_path = "data/Europe_RP500_filled_depth.tif"  # Local path to GeoTIFF
end_date = datetime.date(2023, 6, 10)
start_date = end_date - datetime.timedelta(days=9)  # Past 10 days window

# -------------------------------
# FEATURE COLLECTION
# -------------------------------

# 1. Static Flood Risk
try:
    flood_risk_value = get_flood_risk_from_geotiff(flood_risk_path, lat, lon)
except Exception as e:
    flood_risk_value = None
    print("Flood risk retrieval failed:", e)

# 2. Land Cover Composition
try:
    landcover_pct = get_landcover_percentage(lat, lon)
except Exception as e:
    landcover_pct = {}
    print("Land cover retrieval failed:", e)

# 3. Weather Features (rainfall, temp, etc.)
try:
    weather_raw = get_weather_data(lat, lon, str(start_date), str(end_date))
    rain_features = extract_rain_features(weather_raw)
except Exception as e:
    weather_raw = None
    rain_features = {}
    print("Weather data retrieval failed:", e)

# -------------------------------
# OUTPUT
# -------------------------------

print("\n--- Extracted Features ---")
print("Coordinates:", lat, lon)
print("Date:", end_date)
print("Flood Risk Value:", flood_risk_value)
print("Land Cover Percentages:", landcover_pct)
print("Rain Features (10 Days):", rain_features)
