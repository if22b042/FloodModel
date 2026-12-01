import ee
import folium

import geemap


# Initialize Earth Engine with your project
ee.Initialize(project='utopian-caldron-419513')

def get_watershed_basin(longitude, latitude, max_iterations=2):

    point = ee.Geometry.Point([longitude, latitude])

    basins_lvl5 = ee.FeatureCollection("WWF/HydroATLAS/v1/Basins/level05")
    basins_lvl12 = ee.FeatureCollection("WWF/HydroATLAS/v1/Basins/level12")


    lvl5_basin = basins_lvl5.filterBounds(point).first()


    central_basin = basins_lvl12.filterBounds(point).first()
    central_id = central_basin.get("HYBAS_ID")


    lvl12_in_lvl5 = basins_lvl12.filterBounds(lvl5_basin.geometry())


    merged_fc = ee.FeatureCollection([central_basin])
    current_ids = [central_id]


    for i in range(max_iterations):
        # Select basins whose NEXT_DOWN is in current_ids
        new_upstream = lvl12_in_lvl5.filter(ee.Filter.inList("NEXT_DOWN", current_ids))
        
        # Break if no new basins found
        count = new_upstream.size().getInfo()
        if count == 0:
            break

        # Add new basins to merged collection
        merged_fc = merged_fc.merge(new_upstream)

        # Update current_ids for next iteration
        current_ids = new_upstream.aggregate_array("HYBAS_ID").getInfo()

    # 5️⃣ Merge geometries
    merged_area = merged_fc.union()

    return merged_area

def get_basin(longitude, latitude):

    basins = ee.FeatureCollection("WWF/HydroATLAS/v1/Basins/level12")
    point = ee.Geometry.Point(longitude, latitude)
    basin = basins.filterBounds(point)
    return basin

def display_basin_on_map(basin_fc, center_lat, center_lon, zoom=10, filename="watershed_map.html"):
 
    # Initialize GEE if not already initialized
    geemap.ee_initialize()
    
    # Create Folium map
    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom)
    
    # Add Earth Engine layer
    if isinstance(basin_fc, ee.FeatureCollection):
        # Convert to GeoJSON for Folium
        geojson_data = geemap.ee_to_geojson(basin_fc)
        folium.GeoJson(
            geojson_data,
            style_function=lambda x: {
                'color': 'blue',
                'fillColor': '#0000FF55',
                'weight': 0.2,
                'fillOpacity': 0.3
            }
        ).add_to(m)
    elif isinstance(basin_fc, ee.Image):
        # Add ee.Image using TileLayer
        map_id_dict = basin_fc.getMapId()
        folium.raster_layers.TileLayer(
            tiles=map_id_dict['tile_fetcher'].url_format,
            attr='Google Earth Engine',
            name='Basin Image',
            overlay=True,
            control=True
        ).add_to(m)
    else:
        raise ValueError("basin_fc must be an ee.FeatureCollection or ee.Image")
    
    # Add layer control
    m.add_child(folium.LayerControl())
    
    # Save map
    m.save(filename)
    print(f"Map saved as {filename}")

# Example usage for the Ticino river approx location
def main():
    longitude = 11.3540
    latitude = 46.2980

    basin = get_watershed_basin(longitude, latitude)
    #display_basin_on_map(basin, latitude, longitude, zoom=11, filename="watershed_map.html")
    basin = get_basin(longitude, latitude)
    #display_basin_on_map(basin, latitude, longitude, zoom=11, filename="watershed_map1.html")
    

main()