import requests
import datetime
import sys

def get_flood_risk(latitude: float, longitude: float, date: str) -> str:
    """
    Analyzes flood risk for a given location and date using data from
    the Open-Meteo Flood API.

    The function assesses risk based on river discharge and soil moisture
    relative to historical median and maximum values.

    Args:
        latitude (float): The geographical latitude of the location.
        longitude (float): The geographical longitude of the location.
        date (str): The date to assess in 'YYYY-MM-DD' format.

    Returns:
        str: A string describing the flood risk level.
    """
    api_url = "https://api.open-meteo.com/v1/flood"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ["river_discharge_median", "river_discharge_max", "river_discharge", "soil_moisture_2m"],
        "start_date": date,
        "end_date": date
    }

    try:
        # Fetch the data from the Open-Meteo Flood API
        response = requests.get(api_url, params=params)
        response.raise_for_status()  # Raise an exception for bad status codes
        data = response.json()

        # Check for expected data structure
        if "hourly" not in data or not data["hourly"].get("time"):
            return "No data available for this location and date."

        # Extract relevant hourly data (we'll just use the first hour's data for a daily assessment)
        hourly_data = data["hourly"]
        try:
            current_discharge = hourly_data["river_discharge"][0]
            median_discharge = hourly_data["river_discharge_median"][0]
            max_discharge = hourly_data["river_discharge_max"][0]
            soil_moisture = hourly_data["soil_moisture_2m"][0]
        except (IndexError, TypeError):
            return "Incomplete data for this location. Cannot assess risk."

        # Define thresholds for risk assessment
        # The API provides values in m³/s and m³/m³
        HIGH_DISCHARGE_THRESHOLD = 0.9 * max_discharge # 90% of max historical
        MODERATE_DISCHARGE_THRESHOLD = 1.1 * median_discharge # 110% of median
        HIGH_SOIL_MOISTURE_THRESHOLD = 0.45 # Arbitrary threshold for saturated soil

        # --- Flood Risk Logic ---
        risk_score = 0
        risk_details = []

        # 1. River Level Assessment (Rephrased from "Discharge")
        if current_discharge >= HIGH_DISCHARGE_THRESHOLD:
            risk_score += 3
            risk_details.append(f"River levels are extremely high, approaching historical maximums.")
        elif current_discharge >= MODERATE_DISCHARGE_THRESHOLD:
            risk_score += 2
            risk_details.append(f"River levels are elevated, above the historical median.")
        else:
            risk_details.append(f"River levels are at a normal stage.")

        # 2. Soil Saturation Assessment (Rephrased from "Moisture")
        if soil_moisture >= HIGH_SOIL_MOISTURE_THRESHOLD:
            risk_score += 2
            risk_details.append(f"Soil is highly saturated, increasing potential for flash flooding and runoff.")
        else:
            risk_details.append(f"Soil saturation is at a normal level.")

        # --- Determine Final Risk Level ---
        if risk_score >= 4:
            risk_level = "🚨 High Flood Risk"
        elif risk_score >= 2:
            risk_level = "⚠️ Moderate Flood Risk"
        else:
            risk_level = "✅ Low Flood Risk"

        return f"{risk_level}\n\nAssessment Details:\n- " + "\n- ".join(risk_details)

    except requests.exceptions.RequestException as e:
        return f"An API request error occurred: {e}"
    except Exception as e:
        return f"An unexpected error occurred: {e}"

if __name__ == "__main__":
    # Example usage for a location in the Netherlands (a river basin)
    # This is a location that can be prone to flooding events
    netherlands_lat = 51.75
    netherlands_lon = 5.25
    
    # Check for a specific date in the past
    flood_date = "2023-01-01"
    
    print(f"Assessing flood risk for Latitude: {netherlands_lat}, Longitude: {netherlands_lon} on {flood_date}...")
    risk_assessment = get_flood_risk(netherlands_lat, netherlands_lon, flood_date)
    print("\n" + "-"*30)
    print(risk_assessment)
    print("-" * 30)

    # You can easily change these values to check other locations and dates
    # For example, a mountainous region with snowmelt risk or a tropical region with heavy rainfall
    # (Note: not all locations have data available in the API)
