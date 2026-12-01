import os
import rasterio
import numpy as np
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import time
from scipy.ndimage import generate_binary_structure, binary_erosion
from rasterio.windows import Window
import json
from geopy.exc import GeocoderTimedOut
import folium  # NEW

# Initialize Nominatim geocoder, which uses OpenStreetMap data
geolocator = Nominatim(user_agent="my-watershed-app")

def fill_sinks(dem_data):
    dem_filled = dem_data.copy()
    struct = generate_binary_structure(2, 2)
    old_filled = np.zeros_like(dem_filled)
    
    while not np.array_equal(dem_filled, old_filled):
        old_filled = dem_filled.copy()
        eroded = binary_erosion(dem_filled, structure=struct)
        dem_filled = np.maximum(dem_filled, eroded * dem_filled)
    return dem_filled

def create_watershed_map(coords, output_path="watershed_map.html"):
    """
    Creates an interactive HTML map showing the watershed polygon.
    """
    if not coords:
        print("No coordinates to plot.")
        return

    # Ensure polygon is closed
    if coords[0] != coords[-1]:
        coords.append(coords[0])

    # Folium expects [lat, lon]
    latlon_coords = [(lat, lon) for lon, lat in coords]

    # Center map on polygon centroid
    avg_lat = sum(lat for lat, _ in latlon_coords) / len(latlon_coords)
    avg_lon = sum(lon for _, lon in latlon_coords) / len(latlon_coords)
    m = folium.Map(location=[avg_lat, avg_lon], zoom_start=13)

    # Add polygon to map
    folium.Polygon(latlon_coords, color="blue", weight=2, fill=True, fill_opacity=0.4).add_to(m)

    m.save(output_path)
    print(f"Watershed map saved to {os.path.abspath(output_path)}")

def get_watershed_without_richdem(river_name, dem_file_path):
    print(f"\n--- Starting watershed analysis for: {river_name} ---")

    if not os.path.exists(dem_file_path):
        print(f"Error: DEM file not found at local path: {dem_file_path}")
        return []

    location = None
    retries = 3
    for i in range(retries):
        try:
            location = geolocator.geocode(f"{river_name}, Europe", exactly_one=True, timeout=5)
            if location:
                break
        except GeocoderTimedOut:
            print(f"Geocoding timed out. Retrying... ({i+1}/{retries})")
            time.sleep(2)
        except Exception as e:
            print(f"Error geocoding river name: {e}")
            break
            
    if not location:
        print(f"Error: Could not find coordinates for river name: {river_name} after {retries} attempts.")
        return []

    lat, lon = location.latitude, location.longitude
    print(f"Found river location at: ({lat:.4f}, {lon:.4f})")
    time.sleep(1)

    try:
        with rasterio.open(dem_file_path) as src:
            try:
                global_row, global_col = src.index(lon, lat)
            except IndexError:
                print(f"Error: Coordinates ({lat}, {lon}) are outside the DEM's extent.")
                return []

            tile_width = 50000
            tile_height = 50000
            row_start = max(0, global_row - tile_height // 2)
            col_start = max(0, global_col - tile_width // 2)
            dem_window = Window(col_start, row_start, tile_width, tile_height)
            dem_data = src.read(1, window=dem_window)
            print(f"Successfully read a {tile_width}x{tile_height} pixel tile from the DEM.")

            pour_point = (global_row - row_start, global_col - col_start)
            print(f"Pour point found at local tile index: {pour_point}")

            dem_filled = fill_sinks(dem_data)
        
            rows, cols = dem_data.shape
            flow_direction = np.zeros_like(dem_data, dtype=int)
            for r in range(1, rows - 1):
                for c in range(1, cols - 1):
                    cell_value = dem_filled[r, c]
                    neighbors = [
                        dem_filled[r-1, c-1], dem_filled[r-1, c], dem_filled[r-1, c+1],
                        dem_filled[r, c-1],                    dem_filled[r, c+1],
                        dem_filled[r+1, c-1], dem_filled[r+1, c], dem_filled[r+1, c+1]
                    ]
                    min_neighbor_height = min(neighbors)
                    if min_neighbor_height < cell_value:
                        flow_direction[r, c] = np.argmin(neighbors) + 1
        
            watershed_mask = np.zeros_like(dem_data, dtype=bool)
            queue = [pour_point]
            watershed_mask[pour_point] = True
        
            while queue:
                current_r, current_c = queue.pop(0)
                for dr in [-1, 0, 1]:
                    for dc in [-1, 0, 1]:
                        if dr == 0 and dc == 0:
                            continue
                        neighbor_r, neighbor_c = current_r + dr, current_c + dc
                        if 0 <= neighbor_r < rows and 0 <= neighbor_c < cols and not watershed_mask[neighbor_r, neighbor_c]:
                            if dem_filled[neighbor_r, neighbor_c] > dem_filled[current_r, current_c]:
                                watershed_mask[neighbor_r, neighbor_c] = True
                                queue.append((neighbor_r, neighbor_c))

            watershed_coords = []
            for r in range(rows):
                for c in range(cols):
                    if watershed_mask[r, c] and (
                        r == 0 or r == rows - 1 or
                        c == 0 or c == cols - 1 or
                        not watershed_mask[r-1, c] or not watershed_mask[r+1, c] or
                        not watershed_mask[r, c-1] or not watershed_mask[r, c+1]
                    ):
                        global_r = r + row_start
                        global_c = c + col_start
                        lon_coord, lat_coord = src.xy(global_r, global_c)
                        watershed_coords.append([lon_coord, lat_coord])
        
            if watershed_coords:
                print(f"Successfully computed watershed. Found {len(watershed_coords)} coordinates for the polygon.")
                return watershed_coords
            else:
                print("Error: Watershed polygon coordinates could not be extracted.")
                return []

    except rasterio.errors.RasterioIOError as e:
        print(f"Error reading DEM file with rasterio: {e}")
        return []
    except Exception as e:
        print(f"Error during watershed analysis: {e}")
        return []

def main():
    print("--- Testing Watershed Delimitation from a Local DEM File (without richdem) ---")

    local_dem_path = "A:/Downloads/eudem_dem_4258_europe.tif"
    river_name_to_test = "Ticino"
    
    watershed_coords = get_watershed_without_richdem(river_name_to_test, local_dem_path)
    
    if watershed_coords:
        print(f"\nWatershed Coordinates for {river_name_to_test}:")
        print(json.dumps(watershed_coords[:3], indent=2))
        print("...")
        print(json.dumps(watershed_coords[-3:], indent=2))

        # Create watershed map
        create_watershed_map(watershed_coords, output_path="watershed_map.html")
    else:
        print(f"\nFailed to get watershed coordinates for {river_name_to_test}.")

if __name__ == '__main__':
    main()
