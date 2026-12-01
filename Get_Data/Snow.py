import requests
import pandas as pd
import time
import sys
from config import OPENMETEO_API_KEY 
def get_snow_data(lat, lon, start_date, end_date, api_key=OPENMETEO_API_KEY):
    """
    Fetches snow depth data from Open-Meteo with retry logic.
    """
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["snow_depth"],
        "timezone": "UTC"
    }

    if api_key:
        params["apikey"] = api_key

    retries = 3
    delay_seconds = 1  # Start with a 1-second delay
    for i in range(retries):
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()  # Raise an HTTPError for bad responses

            data = response.json()
            if "error" in data:
                print(f"Open-Meteo API Error: {data.get('reason', 'Unknown error')}", file=sys.stderr)
                return None
            if 'hourly' not in data or not data['hourly'].get('time'):
                print("No hourly data available for the specified location or date range.", file=sys.stderr)
                return None
            return data

        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429 and i < retries - 1:
                print(f"⚠️ Rate limit exceeded. Retrying in {delay_seconds} seconds...", file=sys.stderr)
                time.sleep(delay_seconds)
                delay_seconds *= 2  # Exponential backoff
            else:
                print(f"HTTP Error fetching snow data: {e}", file=sys.stderr)
                print(f"Response text: {e.response.text}", file=sys.stderr)
                return None
        except requests.exceptions.ConnectionError as e:
            print(f"Connection Error fetching snow data: {e}", file=sys.stderr)
            return None
        except Exception as e:
            print(f"An unexpected error occurred: {e}", file=sys.stderr)
            return None
    return None

def main():
    """
    Main function to test the get_snow_data function.
    """
    print("--- Testing get_snow_data function ---")

    # Test case: somewhere with known snow depth
    test_lat, test_lon = 47.41, 9.47  # St. Gallen, Switzerland
    test_start_date = '2023-01-15'
    test_end_date = '2023-01-17'

    snow_data = get_snow_data(
        test_lat, test_lon, test_start_date, test_end_date
    )

    if snow_data and 'hourly' in snow_data:
        print(f"\nHourly snow data for ({test_lat}, {test_lon}) from {test_start_date} to {test_end_date}:")
        
        # Convert to a DataFrame for easier viewing
        df = pd.DataFrame(snow_data['hourly'])
        df['time'] = pd.to_datetime(df['time'])
        print(df.head())
        print(f"\nSample snow depth: {df['snow_depth'].iloc[-1]} {snow_data['hourly_units']['snow_depth']}")
    else:
        print("\nFailed to retrieve snow data.")

if __name__ == '__main__':
    # Ensure requests and pandas are installed: pip install requests pandas
    main()
