import pandas as pd
import os

# --- Configuration ---
# You may need to install pandas: pip install pandas
ORIGINAL_FILE_PATH = 'features/flood_events_features_cleaned.csv'
DAILY_OUTPUT_PATH = 'features/features_daily_correct.csv'
STATIC_OUTPUT_PATH = 'features/features_static_correct.csv'

# Ensure the output directory exists
output_dir = os.path.dirname(DAILY_OUTPUT_PATH)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"Created directory: {output_dir}")

# --- Column Definitions ---
# These lists define the columns for each new file.
# Latitude and Longitude are included in both to allow for merging later.

# Daily features: location, date, target, and all time-series data
daily_cols = [
    'Longitude', 'Latitude', 'Date', 'Target',
    # Snowmelt
    'Snowmelt_-15_days', 'Snowmelt_-14_days', 'Snowmelt_-13_days', 'Snowmelt_-12_days',
    'Snowmelt_-11_days', 'Snowmelt_-10_days', 'Snowmelt_-9_days', 'Snowmelt_-8_days',
    'Snowmelt_-7_days', 'Snowmelt_-6_days', 'Snowmelt_-5_days', 'Snowmelt_-4_days',
    'Snowmelt_-3_days', 'Snowmelt_-2_days', 'Snowmelt_-1_days', 'Snowmelt_0_days',
    # Rainfall
    'Rainfall_-15_days', 'Rainfall_-14_days', 'Rainfall_-13_days', 'Rainfall_-12_days',
    'Rainfall_-11_days', 'Rainfall_-10_days', 'Rainfall_-9_days', 'Rainfall_-8_days',
    'Rainfall_-7_days', 'Rainfall_-6_days', 'Rainfall_-5_days', 'Rainfall_-4_days',
    'Rainfall_-3_days', 'Rainfall_-2_days', 'Rainfall_-1_days', 'Rainfall_0_days',
    # Temperature
    'Temp_-15_days', 'Temp_-14_days', 'Temp_-13_days', 'Temp_-12_days',
    'Temp_-11_days', 'Temp_-10_days', 'Temp_-9_days', 'Temp_-8_days',
    'Temp_-7_days', 'Temp_-6_days', 'Temp_-5_days', 'Temp_-4_days',
    'Temp_-3_days', 'Temp_-2_days', 'Temp_-1_days', 'Temp_0_days',
    # Humidity
    'Humidity_-15_days', 'Humidity_-14_days', 'Humidity_-13_days', 'Humidity_-12_days',
    'Humidity_-11_days', 'Humidity_-10_days', 'Humidity_-9_days', 'Humidity_-8_days',
    'Humidity_-7_days', 'Humidity_-6_days', 'Humidity_-5_days', 'Humidity_-4_days',
    'Humidity_-3_days', 'Humidity_-2_days', 'Humidity_-1_days', 'Humidity_0_days',
]

# Static features: location and all time-independent data
static_cols = [
    'Longitude', 'Latitude', 'FlowAccumulation','Target','Date',
    # Landcover
    'Landcover_Continuous_urban_fabric', 'Landcover_Discontinuous_urban_fabric',
    'Landcover_Industrial_or_commercial_units', 'Landcover_Road_and_rail_networks_and_associated_land',
    'Landcover_Mineral_extraction_sites', 'Landcover_Dump_sites', 'Landcover_Construction_sites',
    'Landcover_Green_urban_areas', 'Landcover_Sport_and_leisure_facilities',
    'Landcover_Non-irrigated_arable_land', 'Landcover_Fruit_trees_and_berry_plantations',
    'Landcover_Pastures', 'Landcover_Complex_cultivation_patterns',
    'Landcover_Agriculture_with_natural_vegetation', 'Landcover_Broad-leaved_forest',
    'Landcover_Coniferous_forest', 'Landcover_Mixed_forest', 'Landcover_Natural_grasslands',
    'Landcover_Moors_and_heathland', 'Landcover_Transitional_woodland-shrub',
    'Landcover_Bare_rocks', 'Landcover_Sparsely_vegetated_areas', 'Landcover_Water_bodies',
    'Landcover_Olive_groves', 'Landcover_Agro-forestry_areas', 'Landcover_Sclerophyllous_vegetation',
    'Landcover_Inland_marshes', 'Landcover_Water_courses', 'Landcover_Vineyards',
    'Landcover_Burnt_areas', 'Landcover_Port_areas', 'Landcover_Beaches,_dunes,_sands',
    'Landcover_Airports', 'Landcover_Peat_bogs', 'Landcover_Intertidal_flats',
    'Landcover_Rice_fields', 'Landcover_Permanently_irrigated_land',
    'Landcover_Annual_crops_associated_with_permanent_crops',
    'Landcover_Glaciers_and_perpetual_snow', 'Landcover_Salt_marshes', 'Landcover_Estuaries',
    'Landcover_Sea_and_ocean',
    # Soil
    'Soil_clay_0_5cm', 'Soil_phh2o_0_5cm', 'Soil_sand_0_5cm', 'Soil_silt_0_5cm',
    'Soil_soc_0_5cm', 'Soil_wv0033_0_5cm', 'Soil_clay_30_60cm', 'Soil_phh2o_30_60cm',
    'Soil_sand_30_60cm', 'Soil_silt_30_60cm', 'Soil_soc_30_60cm', 'Soil_wv0033_30_60cm',
    'Soil_clay_100_200cm', 'Soil_phh2o_100_200cm', 'Soil_sand_100_200cm',
    'Soil_silt_100_200cm', 'Soil_soc_100_200cm', 'Soil_wv0033_100_200cm',
    # Basin and Slope
    'Basin_Area_km2', 'Mean_Slope_percent', 'Elevation_at_Flood_m', 'Slope_at_Flood_percent',
    'Relief_Ratio', 'Drainage_Density_km_per_km2', 'Distance_to_River_m',
    'Flow_Length_to_Outlet_m', 'Mean_TWI',
    # Other
    'q_mean', 'runoff_ratio', 'stream_elas', 'slope_fdc', 'baseflow_index', 'hfd_mean',
    'Q5', 'Q95', 'high_q_freq', 'high_q_dur', 'low_q_freq', 'low_q_dur', 'zero_q_freq',
]

def separate_files(original_path, daily_path, static_path, daily_cols, static_cols):
    """
    Reads a single CSV file, separates it into daily and static feature files,
    and saves them to the specified paths.
    """
    try:
        print(f"Reading original data from '{original_path}'...")
        df = pd.read_csv(original_path)
        print("Data loaded successfully.")

        # Check if all required columns exist in the DataFrame
        missing_daily = [col for col in daily_cols if col not in df.columns]
        missing_static = [col for col in static_cols if col not in df.columns]

        if missing_daily or missing_static:
            print("Error: The following columns are missing from the original file:")
            if missing_daily:
                print(f"Daily columns: {missing_daily}")
            if missing_static:
                print(f"Static columns: {missing_static}")
            return

        # Separate the data into two DataFrames
        daily_df = df[daily_cols]
        # Drop duplicates for static data as it should be constant per location
        static_df = df[static_cols].drop_duplicates(subset=['Longitude', 'Latitude', 'Date'])
        daily_df = df[daily_cols].drop_duplicates(subset=['Longitude', 'Latitude', 'Date'])
        # Save the new files
        print(f"Saving daily features to '{daily_path}'...")
        daily_df.to_csv(daily_path, index=False)

        print(f"Saving static features to '{static_path}'...")
        static_df.to_csv(static_path, index=False)

        print("\nProcess completed successfully!")
        print(f"Daily features saved to: {os.path.abspath(daily_path)}")
        print(f"Static features saved to: {os.path.abspath(static_path)}")

    except FileNotFoundError:
        print(f"Error: The file '{original_path}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    separate_files(ORIGINAL_FILE_PATH, DAILY_OUTPUT_PATH, STATIC_OUTPUT_PATH, daily_cols, static_cols)
