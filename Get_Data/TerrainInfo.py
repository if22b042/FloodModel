import requests
import pandas as pd

def get_soil_information(lat, lon, start_date, end_date, hourly_variables=None, daily_variables=None):
    """
    Fetch soil information (e.g., soil moisture, soil temperature) from Open-Meteo Archive API.
    Dates should be in 'YYYY-MM-DD' format.

    Returns:
        dict: A dictionary containing the requested soil data, or None if an error occurs.
    """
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
        response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
        
        data = response.json()
        return data

    except requests.exceptions.HTTPError as e:
        print(f"HTTP Error fetching soil data: {e}")
        print(f"Response: {response.text}")
        return None
    except requests.exceptions.ConnectionError as e:
        print(f"Connection Error fetching soil data: {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None

def main():
    """
    Main function to test the soil information retrieval.
    """
    print("--- Testing get_soil_information function ---")

    test_lat, test_lon = 48.8566, 2.3522 # Paris, France
    test_start_date = '2023-01-01'
    test_end_date = '2023-01-03'

    # Example: Get hourly temperature and relative humidity (more universally supported)
    soil_data = get_soil_information(
        test_lat, test_lon, test_start_date, test_end_date,
        hourly_variables=["temperature_2m", "relative_humidity_2m"] # Changed to universally supported variables
    )

    if soil_data and 'hourly' in soil_data:
        print(f"\nHourly data for ({test_lat}, {test_lon}) from {test_start_date} to {test_end_date}:")
        if 'time' in soil_data['hourly'] and soil_data['hourly']['time']:
            print(pd.DataFrame(soil_data['hourly']).head())
        else:
            print("Hourly data retrieved, but no data points found for the requested variables/time.")
    else:
        print("\nFailed to retrieve data.")

if __name__ == '__main__':
    # Ensure requests and pandas are installed: pip install requests pandas
    main()
