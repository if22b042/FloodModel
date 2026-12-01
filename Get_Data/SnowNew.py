import pandas as pd
from meteostat import Point, Hourly
from datetime import datetime, timedelta

def get_snow_data(lat, lon, start_date, end_date):
    """
    Fetch snow depth data using Meteostat and return same structure as Open-Meteo.

    Args:
        lat (float): Latitude
        lon (float): Longitude
        start_date (str): 'YYYY-MM-DD'
        end_date (str): 'YYYY-MM-DD'

    Returns:
        dict: {"hourly": {"time": [...], "snow_depth": [...]}, "hourly_units": {"snow_depth": "mm"}}
    """
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    location = Point(lat, lon)

    # Meteostat hourly data
    hourly_data = Hourly(location, start, end).fetch()

    # Snow depth column may not exist; Meteostat uses 'snow' (mm)
    if 'snow' in hourly_data.columns:
        snow_values = hourly_data['snow'].fillna(0).tolist()
    else:
        # If no snow data, return zeros
        snow_values = [0] * len(hourly_data)

    # Time values as ISO strings
    time_values = [ts.isoformat() for ts in hourly_data.index]

    return {
        "hourly": {
            "time": time_values,
            "snow_depth": snow_values
        },
        "hourly_units": {
            "snow_depth": "mm"
        }
    }


# --- Optional test ---
if __name__ == "__main__":
    test_lat, test_lon = 69.65, 18.95# St. Gallen, Switzerland
    test_start_date = "2023-01-15"
    test_end_date = "2023-01-17"

    snow_data = get_snow_data(test_lat, test_lon, test_start_date, test_end_date)
    if snow_data and "hourly" in snow_data:
        df = pd.DataFrame(snow_data["hourly"])
        df["time"] = pd.to_datetime(df["time"])
        print ("coordinates:", test_lat, test_lon)
        print(df.head())
        print(f"Sample snow depth: {df['snow_depth'].iloc[-1]} {snow_data['hourly_units']['snow_depth']}")
    else:
        print("Failed to retrieve snow data.")
