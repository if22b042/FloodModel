import ee
import folium
import geemap

# Initialize Earth Engine with your project
ee.Initialize(project='utopian-caldron-419513')

def get_watershed_basin_with_steps(longitude, latitude, max_iterations=2):
    """
    Get watershed basin and return all intermediate steps for visualization.
    
    Returns:
        dict: Contains 'lvl12_basin', 'lvl5_basin', and 'merged_watershed'
    """
    print(f"\n{'='*60}")
    print(f"STARTING WATERSHED ANALYSIS")
    print(f"Coordinates: {latitude}°N, {longitude}°E")
    print(f"{'='*60}\n")
    
    # Create point geometry
    point = ee.Geometry.Point([longitude, latitude])
    print(f"✓ Created point geometry")
    
    # Load basin collections
    basins_lvl5 = ee.FeatureCollection("WWF/HydroATLAS/v1/Basins/level05")
    basins_lvl12 = ee.FeatureCollection("WWF/HydroATLAS/v1/Basins/level12")
    print(f"✓ Loaded HydroATLAS basin collections (Level 5 & 12)")
    
    # Get level 5 basin (larger regional basin)
    lvl5_basin = basins_lvl5.filterBounds(point).first()
    print(f"\n--- STEP 1: Level 5 Basin (Regional) ---")
    print(f"✓ Found Level 5 basin containing the point")
    
    # Get level 12 basin (smallest/most detailed basin)
    central_basin = basins_lvl12.filterBounds(point).first()
    central_id = central_basin.get("HYBAS_ID")
    print(f"\n--- STEP 2: Level 12 Basin (Local) ---")
    print(f"✓ Found Level 12 basin containing the point")
    print(f"  Basin ID: {central_id.getInfo()}")
    
    # Get all level 12 basins within the level 5 basin
    lvl12_in_lvl5 = basins_lvl12.filterBounds(lvl5_basin.geometry())
    lvl12_count = lvl12_in_lvl5.size().getInfo()
    print(f"✓ Found {lvl12_count} Level 12 basins within the Level 5 basin")
    
    # Initialize recursive watershed tracing
    print(f"\n--- STEP 3: Recursive Upstream Tracing ---")
    print(f"Starting with central basin, tracing upstream connections...")
    print(f"Max iterations: {max_iterations}")
    
    merged_fc = ee.FeatureCollection([central_basin])
    current_ids = [central_id]
    total_basins = 1
    
    for i in range(max_iterations):
        print(f"\n  Iteration {i+1}:")
        print(f"    Searching for basins flowing into {len(current_ids)} current basin(s)...")
        
        # Select basins whose NEXT_DOWN is in current_ids
        new_upstream = lvl12_in_lvl5.filter(ee.Filter.inList("NEXT_DOWN", current_ids))
        
        # Break if no new basins found
        count = new_upstream.size().getInfo()
        if count == 0:
            print(f"    ✗ No upstream basins found. Stopping.")
            break
        
        print(f"    ✓ Found {count} upstream basin(s)")
        
        # Add new basins to merged collection
        merged_fc = merged_fc.merge(new_upstream)
        total_basins += count
        
        # Update current_ids for next iteration
        current_ids = new_upstream.aggregate_array("HYBAS_ID").getInfo()
        print(f"    ✓ Added to watershed (Total basins: {total_basins})")
    
    # Merge geometries
    merged_area = merged_fc.union()
    print(f"\n✓ Merged {total_basins} basins into final watershed geometry")
    
    print(f"\n{'='*60}")
    print(f"ANALYSIS COMPLETE")
    print(f"{'='*60}\n")
    
    return {
        'lvl12_basin': central_basin,
        'lvl5_basin': lvl5_basin,
        'merged_watershed': merged_area,
        'point': point
    }


def display_all_basins_on_map(basins_dict, center_lat, center_lon, zoom=10, filename="watershed_comparison_map.html"):
    """
    Displays all three basin types on a single map with different colors.
    
    Args:
        basins_dict (dict): Dictionary containing lvl12_basin, lvl5_basin, and merged_watershed
        center_lat (float): latitude for map center
        center_lon (float): longitude for map center
        zoom (int): zoom level for the map
        filename (str): filename to save the map HTML
    """
    print(f"Creating interactive map...")
    
    # Initialize GEE if not already initialized
    geemap.ee_initialize()
    
    # Create Folium map
    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom)
    
    # Add Level 5 Basin (Red - largest/background)
    print(f"  Adding Level 5 basin (red)...")
    lvl5_geom = basins_dict['lvl5_basin'].geometry()
    geojson_lvl5 = geemap.ee_to_geojson(lvl5_geom)
    folium.GeoJson(
        geojson_lvl5,
        style_function=lambda x: {
            'color': '#FF0000',
            'fillColor': '#FF000040',
            'weight': 2,
            'fillOpacity': 0.2
        },
        name='Level 5 Basin (Regional)'
    ).add_to(m)
    
    # Add Level 12 Basin (Blue - smallest/central)
    print(f"  Adding Level 12 basin (blue)...")
    lvl12_geom = basins_dict['lvl12_basin'].geometry()
    geojson_lvl12 = geemap.ee_to_geojson(lvl12_geom)
    folium.GeoJson(
        geojson_lvl12,
        style_function=lambda x: {
            'color': '#0000FF',
            'fillColor': '#0000FF80',
            'weight': 2,
            'fillOpacity': 0.4
        },
        name='Level 12 Basin (Local)'
    ).add_to(m)
    
    # Add Merged Watershed (Green - recursive result)
    print(f"  Adding merged watershed (green)...")
    merged_geom = basins_dict['merged_watershed'].geometry()
    geojson_merged = geemap.ee_to_geojson(merged_geom)
    folium.GeoJson(
        geojson_merged,
        style_function=lambda x: {
            'color': '#00FF00',
            'fillColor': '#00FF0060',
            'weight': 3,
            'fillOpacity': 0.3
        },
        name='Merged Watershed (Recursive)'
    ).add_to(m)
    
    # Add the original point marker
    print(f"  Adding center point marker...")
    folium.Marker(
        location=[center_lat, center_lon],
        popup=f'Analysis Point<br>{center_lat}°N, {center_lon}°E',
        icon=folium.Icon(color='black', icon='info-sign')
    ).add_to(m)
    
    # Add layer control
    m.add_child(folium.LayerControl())
    
    # Add legend
    legend_html = '''
    <div style="position: fixed; 
                bottom: 50px; right: 50px; width: 220px; height: 150px; 
                background-color: white; border:2px solid grey; z-index:9999; 
                font-size:14px; padding: 10px">
    <p style="margin: 0; font-weight: bold;">Basin Layers</p>
    <p style="margin: 5px 0;"><span style="color: red;">■</span> Level 5 Basin (Regional)</p>
    <p style="margin: 5px 0;"><span style="color: blue;">■</span> Level 12 Basin (Local)</p>
    <p style="margin: 5px 0;"><span style="color: green;">■</span> Merged Watershed (Recursive)</p>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    
    # Save map
    m.save(filename)
    print(f"\n✓ Map saved as '{filename}'")
    print(f"\nLegend:")
    print(f"  🔴 Red    = Level 5 Basin (regional context)")
    print(f"  🔵 Blue   = Level 12 Basin (starting point)")
    print(f"  🟢 Green  = Merged Watershed (recursive upstream trace)")


# Example usage for the Ticino river approx location
def main():
    longitude = 11.3540
    latitude = 46.2980
    
    # Get all basin data with detailed step output
    basins = get_watershed_basin_with_steps(longitude, latitude, max_iterations=2)
    
    # Display all three layers on one map
    display_all_basins_on_map(basins, latitude, longitude, zoom=10, filename="watershed_comparison_map.html")
    
    print(f"\n🎉 Done! Open 'watershed_comparison_map.html' to view the results.")


if __name__ == "__main__":
    main()