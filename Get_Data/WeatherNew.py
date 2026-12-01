import pandas as pd
from meteostat import Point, Daily, Hourly
from datetime import datetime

def get_weather_data(lat, lon, start_date, end_date, daily_variables=None, hourly_variables=None):
    """
    Fetch weather data using Meteostat and return in the same structure as Open-Meteo.
    
    Args:
        lat (float): Latitude
        lon (float): Longitude
        start_date (str): 'YYYY-MM-DD'
        end_date (str): 'YYYY-MM-DD'
        daily_variables (list): List of daily variables, e.g., ["precipitation_sum", "temperature_2m_max"]
        hourly_variables (list): List of hourly variables, e.g., ["temperature_2m", "relative_humidity_2m"]
    
    Returns:
        dict: {"daily": {...}, "hourly": {...}}
    """
    if not daily_variables and not hourly_variables:
        print("Error: Must request at least one of daily_variables or hourly_variables.")
        return None

    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    location = Point(lat, lon)

    result = {}

    # --- Daily data ---
    if daily_variables:
        daily_data = Daily(location, start, end).fetch()
        daily_dict = {}
        for var in daily_variables:
            if var == "precipitation_sum" and "prcp" in daily_data.columns:
                daily_dict["precipitation_sum"] = daily_data["prcp"].fillna(0).tolist()
            elif var == "temperature_2m_max" and "tmax" in daily_data.columns:
                daily_dict["temperature_2m_max"] = daily_data["tmax"].fillna(0).tolist()
            elif var == "temperature_2m_min" and "tmin" in daily_data.columns:
                daily_dict["temperature_2m_min"] = daily_data["tmin"].fillna(0).tolist()
            # Add more mappings if needed
            else:
                daily_dict[var] = [0] * len(daily_data)
        result["daily"] = daily_dict

    # --- Hourly data ---
    if hourly_variables:
        hourly_data = Hourly(location, start, end).fetch()
        hourly_dict = {}
        for var in hourly_variables:
            if var == "temperature_2m" and "temp" in hourly_data.columns:
                hourly_dict["temperature_2m"] = hourly_data["temp"].fillna(0).tolist()
            elif var == "relative_humidity_2m" and "rhum" in hourly_data.columns:
                hourly_dict["relative_humidity_2m"] = hourly_data["rhum"].fillna(0).tolist()
            # Add more mappings if needed
            else:
                hourly_dict[var] = [0] * len(hourly_data)
        result["hourly"] = hourly_dict

    return result


# --- Optional test ---
if __name__ == "__main__":
    test_lat, test_lon = 48.8566, 2.3522
    test_start_date = "2023-01-01"
    test_end_date = "2023-01-05"

    data = get_weather_data(
        test_lat, test_lon, test_start_date, test_end_date,
        daily_variables=["precipitation_sum", "temperature_2m_max"],
        hourly_variables=["temperature_2m", "relative_humidity_2m"]
    )

    import pprint
    pprint.pprint(data)
