import pandas as pd
import os
import requests
from config import OPENMETEO_API_KEY 
def get_weather_data(lat, lon, start_date, end_date, daily_variables=None, hourly_variables=None, api_key=OPENMETEO_API_KEY):
    """
    Returns:
        dict: A dictionary containing the requested daily and/or hourly weather data,
              or None if an error occurs.
    """
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "UTC"
    }

    if daily_variables:
        params["daily"] = daily_variables
    if hourly_variables:
        params["hourly"] = hourly_variables

    # Ensure at least one of daily or hourly variables is requested
    if not daily_variables and not hourly_variables:
        print("Error: Must request at least one of daily_variables or hourly_variables.")
        return None
    if api_key:
        params["apikey"] = api_key

    response = requests.get(url, params=params)
    
    if response.status_code == 200:
        data = response.json()
        return data
    else:
        print(f"Error fetching weather data: {response.status_code}")
        print(f"Response: {response.text}")
        return None

def main():
    # Test for get_weather_data function - Both Daily and Hourly data
    print("--- Testing get_weather_data function (Combined Daily and Hourly) ---")
    test_lat, test_lon = 48.8566, 2.3522 # Paris, France
    test_start_date = '2023-01-01'
    test_end_date = '2023-01-05'

    combined_weather_data = get_weather_data(
        test_lat, test_lon, test_start_date, test_end_date,
        daily_variables=["precipitation_sum", "temperature_2m_max"],
        hourly_variables=["temperature_2m", "relative_humidity_2m"]
    )

    if combined_weather_data:
        if 'daily' in combined_weather_data:
            print(f"Combined weather data (Daily) for ({test_lat}, {test_lon}) from {test_start_date} to {test_end_date}:")
            print(pd.DataFrame(combined_weather_data['daily']))
        if 'hourly' in combined_weather_data:
            print(f"Combined weather data (Hourly) for ({test_lat}, {test_lon}) from {test_start_date} to {test_end_date}:")
            print(pd.DataFrame(combined_weather_data['hourly']).head())
    else:
        print("Failed to retrieve combined weather data.")


if __name__ == '__main__':
    main()
