import pandas as pd
import os
import requests
import time

def geocode_location(location_str, country_str=None):
    """
    Geocodes a location string, optionally with a country, using OpenStreetMap's Nominatim API.
    Returns a tuple (lat, lon) or (None, None) if failed.
    """
    base_url = "https://nominatim.openstreetmap.org/search"
    query = f"{location_str}"
    if country_str:
        query += f", {country_str}"

    params = {"q": query, "format": "json", "limit": 1}
    headers = {"User-Agent": "FloodAnalysisApp/1.0 (your_email@example.com)"}

    try:
        response = requests.get(base_url, params=params, headers=headers)
        response.raise_for_status()
        results = response.json()
        if results:
            return float(results[0]["lat"]), float(results[0]["lon"])
        return None, None
    except (requests.exceptions.RequestException, ValueError, KeyError):
        return None, None

def get_flood_events(file_path='data/em_dat.xlsx', limit=None):
    """
    Loads disaster data from Excel, filters for floods, adds geocoded coordinates,
    and combines Start Year/Month/Day into a full date column.
    """
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return pd.DataFrame()

    try:
        # Read all necessary columns including month and day
        needed_cols = ['Disaster Type', 'Location', 'Country', 'Latitude', 'Longitude',
                       'Start Year', 'Start Month', 'Start Day']
        df = pd.read_excel(file_path, usecols=needed_cols, engine='openpyxl')

        # Clean column names
        df.columns = df.columns.str.strip().str.replace(' ', '_', regex=False).str.replace('.', '', regex=False).str.lower()

        # Filter flood events
        flood_events = df[df['disaster_type'].str.contains('flood', case=False, na=False)].copy()

        # Apply limit if specified
        if limit is not None:
            flood_events = flood_events.head(limit)

        # Default coordinates from file
        flood_events['Final_Latitude'] = flood_events.get('latitude', pd.NA)
        flood_events['Final_Longitude'] = flood_events.get('longitude', pd.NA)

        # Geocode missing coordinates
        for index, row in flood_events.iterrows():
            print("row done")
            location = row.get('location')
            country = row.get('country')
            if pd.notna(location) and location.strip():
                lat, lon = geocode_location(location, country)
                if lat is not None and lon is not None:
                    flood_events.loc[index, 'Final_Latitude'] = lat
                    flood_events.loc[index, 'Final_Longitude'] = lon
            time.sleep(1)  # Respect Nominatim rate limit

        # Combine year/month/day into full date
        flood_events['date'] = pd.to_datetime({
            'year': flood_events['start_year'],
            'month': flood_events['start_month'],
            'day': flood_events['start_day']
        }, errors='coerce')

        # Select and rename final columns
        final_cols_to_select = ['date', 'country', 'disaster_type', 'Final_Latitude', 'Final_Longitude']
        for col in ['date', 'country', 'disaster_type']:
            if col not in flood_events.columns:
                print(f"Error: Essential column '{col}' missing.")
                return pd.DataFrame()

        flood_events = flood_events[final_cols_to_select].rename(columns={
            'country': 'Country',
            'disaster_type': 'Disaster Type',
            'Final_Latitude': 'Latitude',
            'Final_Longitude': 'Longitude'
        })

        flood_events.dropna(subset=['Latitude', 'Longitude', 'date'], inplace=True)

        return flood_events

    except Exception as e:
        print(f"An error occurred while processing the Excel file: {e}")
        return pd.DataFrame()

def main():
    script_dir = os.path.dirname(__file__)
    excel_file_path = os.path.join(script_dir, 'data', 'em_dat.xlsx')
    output_dir = os.path.join(script_dir, 'Cleaned_Data')
    os.makedirs(output_dir, exist_ok=True)
    output_csv_path = os.path.join(output_dir, 'Cleaned_Data.csv')

    print(f"Reading Data from: {excel_file_path}\n")
    all_floods = get_flood_events(excel_file_path)

    if not all_floods.empty:
        print("Flood Events:")
        print(all_floods.head(50).to_string(index=False))
        print(f"\nTotal flood events found: {len(all_floods)}")

        # Save full date CSV
        all_floods.to_csv(output_csv_path, index=False)
        print(f"\nCleaned data saved to: {output_csv_path}")
    else:
        print("No flood events found or an error occurred.")

if __name__ == '__main__':
    main()
