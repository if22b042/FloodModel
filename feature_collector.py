import os
import time
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon
from Get_Data.Watershed_API import get_watershed_basin
from Get_Data.FlowAccumulation import get_flow_accumulation, download_flow_accumulation
from Metheorological_processing import analyze_basin_hydrology
from Get_Data import openmeteoquota
from Get_Data import Landcover, TerrainInfoArea, RiverDischarge, SoilProperties, topography
import rasterio
from Get_Data.RiverDischarge import compute_basin_features

from datetime import datetime, timedelta
from config import OPENMETEO_API_KEY
import csv

# Paths
combined_csv_path = "Get_Data/Cleaned_Data/Combined_Flood_Events_new.csv"
results_folder = "features"
os.makedirs(results_folder, exist_ok=True)
output_feature_collection = os.path.join(results_folder, "flood_events_featuresFinal.csv")

# Load flood events
df = pd.read_csv(combined_csv_path)
gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.Longitude, df.Latitude), crs="EPSG:4326")

# --- LIMIT TO 10 EVENTS ---
MAX_EVENTS =  516
START_ROW = 0
gdf = gdf.iloc[START_ROW:START_ROW + MAX_EVENTS]

feature_rows = []

total_start = time.time()

write_header = not os.path.exists(output_feature_collection)

# Open CSV once for appending
with open(output_feature_collection, mode="a", newline="", encoding="utf-8") as f:
    writer = None

    for idx, row in gdf.iterrows():
        event_start = time.time()
        lon, lat, date = row["Longitude"], row["Latitude"], row["date"]
        print(f"\n⚡ Processing event {idx+1}/{len(gdf)}: {lat}, {lon}, {date}")

        target_value = 1 if str(row.get("Type", "")).strip().lower() == "real flood" else 0

        # 1️⃣ Basin extraction
        t1 = time.time()
        basin_fc = None
        try:
            basin_fc = get_watershed_basin(lon, lat)
        except Exception as e:
            print(f"  ⚠️ Basin extraction failed: {e}")
        if basin_fc is None:
            print("  ⚠️ Basin not found, skipping event")
            continue
        print(f"  Basin extraction took {time.time() - t1:.2f} sec")

        basin_geom = None
        try:
            basin_geom = basin_fc.geometry()
        except Exception as e:
            print(f"  ⚠️ Basin geometry failed: {e}")

        # 7️⃣ Topography
        t6 = time.time()
        topo_dict = {}
        try:
            if basin_fc is not None:
                topo_dict = topography.get_topographic_features(basin_fc, lon, lat) or {}
        except Exception as e:
            print(f"  ⚠️ Topography computation failed: {e}")
        print(f"  Topography took {time.time() - t6:.2f} sec")

        # 2️⃣ Flow accumulation
        t2 = time.time()
        flow_value = None
        try:
            flow_acc_img = get_flow_accumulation(basin_fc)
            if flow_acc_img is None or flow_acc_img.geometry() is None:
                print("  ⚠️ Flow accumulation unavailable")
            else:
                raster_filename = f"Get_Data/FlowAccumulationFolder/flow_acc_{idx}.tif"
                flow_acc_raster_path = download_flow_accumulation(flow_acc_img, filename=raster_filename)
                with rasterio.open(flow_acc_raster_path) as src:
                    coords = [(lon, lat)]
                    flow_value = list(src.sample(coords))[0][0]
        except Exception as e:
            print(f"  ⚠️ Flow accumulation failed: {e}")
        print(f"  Flow accumulation took {time.time() - t2:.2f} sec")

        # --- Meteorology with fail-safe ---
        meteo_dict = {}
        skip_event = False  # flag to skip the entire row if meteorology fails

        if pd.isna(date):
            print("  ⚠️ Missing date, skipping meteorology")
            skip_event = True
        else:
            flood_date = datetime.strptime(str(date), "%Y-%m-%d")
            start_date = flood_date - timedelta(days=15)
            end_date = flood_date
            start_date_str = start_date.strftime("%Y-%m-%d")
            end_date_str = end_date.strftime("%Y-%m-%d")

            try:
                basin_area = topo_dict.get("Basin_Area_km2", None)
                if basin_geom and basin_area:
                    meteo_features = analyze_basin_hydrology(
                        basin_geom, start_date_str, end_date_str, 5, 8, basin_area_m2=basin_area
                    )
                    if not meteo_features:
                        print("  ⚠️ Meteorological processing returned no data, skipping event")
                        skip_event = True
                    else:
                        for daily in meteo_features:
                            day_offset = (datetime.strptime(daily["date"], "%Y-%m-%d") - flood_date).days
                            suffix = f"{day_offset}_days"
                            meteo_dict[f"Snowmelt_{suffix}"] = f"{daily.get('snowmelt_volume_m3', 0):.5f} l"
                            meteo_dict[f"Rainfall_{suffix}"] = f"{daily.get('rainfall_volume_m3', 0):.5f} l"
                            meteo_dict[f"Temp_{suffix}"] = f"{daily.get('avg_temp_celsius', 0):.2f} °C"
                            meteo_dict[f"Humidity_{suffix}"] = f"{daily.get('avg_humidity_percent', 0):.2f} %"
                else:
                    print("  ⚠️ Missing basin area or geometry, skipping meteorology")
                    skip_event = True
            except Exception as e:
                print(f"  ⚠️ Meteorological features failed: {e}")
                skip_event = True

        # Skip the row entirely if meteorology failed
        if skip_event:
            print(f"⚠️ Skipping event {idx+1} entirely due to meteorology failure")
            continue


        # 4️⃣ Landcover
        t4 = time.time()
        landcover_dict = {}
        try:
            if basin_geom is not None:
                coords_list = basin_geom.coordinates().getInfo()
                if coords_list:
                    shapely_polygon = Polygon([(lon, lat) for lon, lat in coords_list[0]])
                    lc_percentages = Landcover.get_landcover_percentages(shapely_polygon) or {}
                    for cls, pct in lc_percentages.items():
                        landcover_dict[f"Landcover_{cls.replace(' ', '_')}"] = f"{pct:.2f}%"
        except Exception as e:
            print(f"  ⚠️ Landcover computation failed: {e}")
        print(f"  Landcover took {time.time() - t4:.2f} sec")

        # 5️⃣ Terrain info
        t5 = time.time()
        terrain_dict = {}
        try:
            if basin_geom is not None:
                coords_list = basin_geom.coordinates().getInfo()
                if coords_list:
                    polygon_coords = [(lat, lon) for lon, lat in coords_list[0]]
                    soil_data = TerrainInfoArea.get_soil_info_for_polygon(
                        polygon_coords, start_date_str, end_date_str,
                        hourly_variables=[
                            "soil_temperature_0cm", "soil_temperature_6cm", "soil_temperature_18cm", "soil_temperature_54cm",
                            "soil_moisture_0_to_1cm", "soil_moisture_3_to_9cm", "soil_moisture_9_to_27cm", "soil_moisture_27_to_81cm"
                        ]
                    )
                    if soil_data and "daily" in soil_data:
                        for var_name, daily_values in soil_data["daily"].items():
                            if daily_values is not None:
                                terrain_dict[var_name] = daily_values
        except Exception as e:
            print(f"  ⚠️ Terrain computation failed: {e}")
        print(f"  Terrain info took {time.time() - t5:.2f} sec")

        # 6️⃣ Soil properties
        soil_dict = {}
        try:
            soil_data = SoilProperties.get_soil_data(lon, lat)
            if soil_data:
                if "error" in soil_data:
                    print(f"  ⚠️ Soil data retrieval failed: {soil_data['error']}")
                else:
                    for depth_label, properties in soil_data.items():
                        if properties:
                            for prop_name, value in properties.items():
                                col_name = f"Soil_{prop_name}_{depth_label.replace('-', '_')}"
                                soil_dict[col_name] = value
        except Exception as e:
            print(f"  ⚠️ Soil computation failed: {e}")

        # 9️⃣ River discharge
        discharge_dict = {}
        if pd.isna(date):
            print("  ⚠️ Missing date, skipping discharge")
        else:
            try:
                discharge_da = RiverDischarge.get_discharge(lat, lon, start_date_str, end_date_str)
                if discharge_da is not None and discharge_da.size > 0:
                    for i, t in enumerate(discharge_da.time.values):
                        t_date = pd.to_datetime(t)
                        day_offset = (t_date - flood_date).days
                        discharge_dict[f"Discharge_{day_offset}_days"] = float(discharge_da.isel(time=i).item())
            except Exception as e:
                print(f"  ⚠️ River discharge fetch failed: {e}")
        basin_extra_dict = {}
        try:
            if basin_geom is not None and not pd.isna(date):
                extra_features = compute_basin_features(basin_geom, str(date), api_key=OPENMETEO_API_KEY)
                if extra_features:
                    basin_extra_dict.update(extra_features)
        except Exception as e:
            print(f"  ⚠️ compute_basin_features failed: {e}")
        # ✅ Collect features safely
        feature_rows.append({
            "Longitude": lon,
            "Latitude": lat,
            "Date": date,
            "Target": target_value,
            "FlowAccumulation": flow_value,
            **meteo_dict,
            **landcover_dict,
            **terrain_dict,
            **discharge_dict,
            **soil_dict,
            **topo_dict,
            **basin_extra_dict  # <-- new features added here
        })

        feature_row = {
            "Longitude": lon,
            "Latitude": lat,
            "Date": date,
            "Target": target_value,
            "FlowAccumulation": flow_value,
            **meteo_dict,
            **landcover_dict,
            **terrain_dict,
            **discharge_dict,
            **soil_dict,
            **topo_dict,
            **basin_extra_dict  # <-- new features added here
        }



        if writer is None:
            # First row → initialize writer
            fieldnames = list(feature_row.keys())
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
                write_header = False

        else:
            # Check if new keys appeared
            new_keys = set(feature_row.keys()) - set(writer.fieldnames)
            if new_keys:
                # Expand fieldnames
                writer.fieldnames.extend(new_keys)
                # Rewrite header with expanded fieldnames
                f.seek(0, os.SEEK_END)  # move to end
                writer = csv.DictWriter(f, fieldnames=writer.fieldnames)


        # Write the row immediately
        writer.writerow(feature_row)


        print(f"✅ Event {idx+1} completed in {time.time() - event_start:.2f} sec")


# --- End global timer ---
total_end = time.time()
print(f"\n🏁 ALL EVENTS COMPLETED in {total_end - total_start:.2f} sec")

# Save structured CSV
feature_df = pd.DataFrame(feature_rows)
feature_df.to_csv(output_feature_collection, index=False)
print(f"📂 Results saved to {output_feature_collection}")
