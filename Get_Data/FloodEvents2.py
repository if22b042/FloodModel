import pandas as pd
import os

def get_flood_events(file_path='data/em_dat.xlsx', limit=None):
    """
    Loads flood events from an Excel file, combines Start Year/Month/Day into a single date column,
    and returns a DataFrame with coordinates and other essential info.
    """
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}")
        return pd.DataFrame()

    try:
        needed_cols = ['Disaster Type', 'Location', 'Country', 'Latitude', 'Longitude', 
                       'Start Year', 'Start Month', 'Start Day']
        df = pd.read_excel(file_path, usecols=needed_cols, engine='openpyxl')

        # Clean column names
        df.columns = df.columns.str.strip().str.replace(' ', '_', regex=False).str.replace('.', '', regex=False).str.lower()
        
        # Filter only floods
        flood_events = df[df['disaster_type'].str.contains('flood', case=False, na=False)].copy()

        # Apply limit if specified
        if limit is not None:
            flood_events = flood_events.head(limit)

        # Combine Start Year, Month, Day into one date column
        flood_events['date'] = pd.to_datetime({
            'year': flood_events['start_year'],
            'month': flood_events['start_month'],
            'day': flood_events['start_day']
        }, errors='coerce')

        # Select and rename final columns
        final_cols_to_select = ['date', 'country', 'disaster_type', 'latitude', 'longitude']
        flood_events = flood_events[final_cols_to_select].rename(columns={
            'country': 'Country',
            'disaster_type': 'Disaster Type',
            'latitude': 'Latitude',
            'longitude': 'Longitude'
        })

        # Drop rows with missing essential info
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

    all_floods = get_flood_events(excel_file_path)

    if not all_floods.empty:
        # Format date as YYYY-MM-DD string
        all_floods['date'] = all_floods['date'].dt.strftime('%Y-%m-%d')

        print(all_floods.head(50).to_string(index=False))
        all_floods.to_csv(output_csv_path, index=False)
        print(f"\nCleaned data saved to: {output_csv_path}")
    else:
        print("No flood events found or an error occurred.")


if __name__ == '__main__':
    main()
