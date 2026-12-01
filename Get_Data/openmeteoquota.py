# Get_Data/OpenMeteo_quota_test.py
from Get_Data.Weather import get_weather_data

def can_fetch_meteo(lat, lon):
    """
    Makes a single test call to Open-Meteo to check if API is available.
    Returns True if the call succeeds, False otherwise.
    """
    try:
        test_date = "2023-01-01"  # any arbitrary date
        response = get_weather_data(
            lat,
            lon,
            test_date,
            test_date,
            daily_variables=["precipitation_sum"],
            hourly_variables=["temperature_2m"]
        )
        return bool(response)  # True if we got valid data
    except Exception as e:
        print(f"⚠️ Open-Meteo test call failed: {e}")
        return False
