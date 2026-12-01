import pandas as pd
import folium
from folium.plugins import MarkerCluster

import pandas as pd
import folium

def create_emdat_map(csv_path, output_html="emdat_map.html"):
    """
    Creates a simple interactive map of EMDAT disaster events.
    Plots each event as a dot on a map of Europe.
    
    Expected CSV columns:
        - 'Latitude' / 'Lat'
        - 'Longitude' / 'Lon'
    """
    # Load CSV
    df = pd.read_csv(csv_path)

    # Detect coordinate columns
    lat_col = next((c for c in df.columns if c.lower() in ["lat", "latitude"]), None)
    lon_col = next((c for c in df.columns if c.lower() in ["lon", "lng", "longitude"]), None)
    if lat_col is None or lon_col is None:
        raise ValueError("CSV must contain latitude and longitude columns.")

    # Drop rows with missing coordinates
    df = df.dropna(subset=[lat_col, lon_col])

    # Create map centered on Europe
    m = folium.Map(location=[54.5, 15.0], zoom_start=4, tiles="CartoDB positron")

    # Add simple dots
    for _, row in df.iterrows():
        lat, lon = float(row[lat_col]), float(row[lon_col])
        folium.CircleMarker(
            location=[lat, lon],
            radius=3,
            color="blue",
            fill=True,
            fill_opacity=0.7
        ).add_to(m)

    # Save to HTML
    m.save(output_html)
    print(f"✅ Map saved to {output_html}")

import pandas as pd
import folium

def create_dual_emdat_map(fake_csv, real_csv, output_html="emdat_map.html"):
    """
    Creates an interactive map with two sets of points:
      - fake_csv (combined dataset, shown as blue dots)
      - real_csv (real dataset only, shown as red dots)

    Expected CSV columns:
        - 'Latitude' / 'Lat'
        - 'Longitude' / 'Lon'
    """
    def load_coords(path):
        df = pd.read_csv(path)
        lat_col = next((c for c in df.columns if c.lower() in ["lat", "latitude"]), None)
        lon_col = next((c for c in df.columns if c.lower() in ["lon", "lng", "longitude"]), None)
        if lat_col is None or lon_col is None:
            raise ValueError(f"{path} must contain latitude and longitude columns.")
        df = df.dropna(subset=[lat_col, lon_col])
        return df[[lat_col, lon_col]].astype(float).values.tolist()

    fake_points = load_coords(fake_csv)
    real_points = load_coords(real_csv)

    # Create map centered on Europe
    m = folium.Map(location=[54.5, 15.0], zoom_start=4, tiles="CartoDB positron")

    # Fake (blue)
    for lat, lon in fake_points:
        folium.CircleMarker(
            location=[lat, lon],
            radius=3,
            color="blue",
            fill=True,
            fill_opacity=0.6
        ).add_to(m)

    # Real (red)
    for lat, lon in real_points:
        folium.CircleMarker(
            location=[lat, lon],
            radius=3,
            color="red",
            fill=True,
            fill_opacity=0.7
        ).add_to(m)

    # Save to HTML
    m.save(output_html)
    print(f"✅ Map saved to {output_html} with {len(fake_points)} fake (blue) and {len(real_points)} real (red) points.")

import pandas as pd
import folium
import time
from Get_Data.Watershed_API import get_watershed_basin

def plot_basins_from_csv(csv_path, output_html="basins_map.html", max_events=120):
    """
    Reads event coordinates from a CSV, extracts basin polygons using get_watershed_basin,
    and plots them on an interactive HTML map.

    Args:
        csv_path (str): Path to CSV with 'Latitude' and 'Longitude' columns.
        output_html (str): File to save HTML map.
        max_events (int): Limit number of basins (to avoid very large maps).
    """
    # Load CSV
    df = pd.read_csv(csv_path)
    lat_col = next((c for c in df.columns if c.lower() in ["lat", "latitude"]), None)
    lon_col = next((c for c in df.columns if c.lower() in ["lon", "lng", "longitude"]), None)
    if lat_col is None or lon_col is None:
        raise ValueError("CSV must contain latitude and longitude columns.")
    
    # Subset to avoid overloading
    df = df.dropna(subset=[lat_col, lon_col]).iloc[:max_events]

    # Create base map (Europe center)
    m = folium.Map(location=[54.5, 15.0], zoom_start=4, tiles="CartoDB positron")

    # Loop through points
    for idx, row in df.iterrows():
        lat, lon = float(row[lat_col]), float(row[lon_col])
        print(f"\n⚡ Extracting basin for event {idx+1} at ({lat:.3f}, {lon:.3f})...")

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



        # Add basin polygon (GeoJSON)
        try:
            folium.GeoJson(
                basin_fc.getInfo(),  # Convert EE object to GeoJSON dict
                name=f"Basin {idx+1}",
                style_function=lambda x: {
                    "color": "blue",
                    "weight": 2,
                    "fillOpacity": 0
                },
                tooltip=f"Basin {idx+1}"
            ).add_to(m)
        except Exception as e:
            print(f"  Could not add basin polygon: {e}")

    # Save to HTML
    m.save(output_html)

if __name__ == '__main__':
   create_emdat_map("Get_Data/Cleaned_Data/Cleaned_Data.csv", "emdat_map.html")
   plot_basins_from_csv("Get_Data/Cleaned_Data/Cleaned_Data.csv", "basins_map.html")

  # create_dual_emdat_map("Get_Data/Cleaned_Data/Combined_Flood_Events_new.csv", "Get_Data/Cleaned_Data/Cleaned_Data.csv", "emdat_map.html")

