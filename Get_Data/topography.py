import ee
import math
# Initialize Earth Engine
ee.Initialize(project="utopian-caldron-419513")

def get_topographic_features(basin_fc, flood_lon, flood_lat):
    """
    Compute geomorphological and topographic features for a basin and flood location.
    """
    basin_geom = basin_fc.geometry()
    dem = ee.Image("USGS/SRTMGL1_003")  # 30m DEM

    # Basin area (km²)
    basin_area_km2 = basin_geom.area().divide(1e6).getInfo()

    # DEM clipped to basin
    dem_clipped = dem.clip(basin_geom)

    # Mean slope (%) over basin
    slope = ee.Terrain.slope(dem_clipped)
    mean_slope = slope.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=basin_geom, scale=90, maxPixels=1e9
    ).get("slope").getInfo()

    # Elevation at flood point
    flood_point = ee.Geometry.Point([flood_lon, flood_lat])
    elevation_value = dem.sample(flood_point, scale=30).first().get("elevation").getInfo()

    # Slope at flood point
    slope_value = slope.sample(flood_point, scale=30).first().get("slope").getInfo()

    # Relief ratio (max - min elevation / basin length)
    elev_stats = dem_clipped.reduceRegion(
        reducer=ee.Reducer.minMax(), geometry=basin_geom, scale=90, maxPixels=1e9
    )
    elev_min = elev_stats.get("elevation_min").getInfo()
    elev_max = elev_stats.get("elevation_max").getInfo()
    basin_length_km = math.sqrt(basin_area_km2)
    relief_ratio = (elev_max - elev_min) / basin_length_km if basin_length_km > 0 else None

    # Drainage density
    flow_acc = ee.Image("WWF/HydroSHEDS/15ACC")
    streams = flow_acc.gt(1000).selfMask()
    pixel_length = ee.Image.pixelArea().sqrt().divide(1000)  # km
    stream_length = pixel_length.updateMask(streams).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=basin_geom, scale=90, maxPixels=1e9
    ).get("area")
    stream_length_val = stream_length.getInfo() if stream_length else 0
    drainage_density = stream_length_val / basin_area_km2 if basin_area_km2 > 0 else None

    # Distance to nearest river
    distance_img = streams.fastDistanceTransform(90).sqrt().multiply(90)
    distance_to_river = distance_img.sample(flood_point, scale=90).first().get("distance").getInfo()

    # Flow length to outlet (approximate as max basin dimension)
    basin_bounds = basin_geom.bounds().coordinates().getInfo()[0]
    lons = [p[0] for p in basin_bounds]
    lats = [p[1] for p in basin_bounds]
    lon_range_km = (max(lons) - min(lons)) * 111  # rough km conversion
    lat_range_km = (max(lats) - min(lats)) * 111
    flow_length = math.sqrt(lon_range_km**2 + lat_range_km**2) * 1000  # meters

    # TWI proxy
    upslope_area = flow_acc.select("b1").multiply(900)  # m²
    slope_rad = slope.multiply(math.pi / 180)
    twi = upslope_area.divide(slope_rad.tan()).log()
    mean_twi = twi.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=basin_geom, scale=90, maxPixels=1e9
    ).get("b1")
    mean_twi_val = mean_twi.getInfo() if mean_twi else None

    return {
        "Basin_Area_km2": basin_area_km2,
        "Mean_Slope_percent": mean_slope,
        "Elevation_at_Flood_m": elevation_value,
        "Slope_at_Flood_percent": slope_value,
        "Relief_Ratio": relief_ratio,
        "Drainage_Density_km_per_km2": drainage_density,
        "Distance_to_River_m": distance_to_river,
        "Flow_Length_to_Outlet_m": flow_length,
        "Mean_TWI": mean_twi_val,
    }

# ---------------- MAIN TEST ----------------
def main():
    from Watershed_API import get_watershed_basin

    # Example: Ticino river basin
    lon, lat = 8.5, 45.7
    basin_fc = get_watershed_basin(lon, lat)

    if basin_fc is None:
        print("❌ Basin not found.")
        return

    print("✅ Basin retrieved, extracting features...")
    topo_features = get_topographic_features(basin_fc, lon, lat)

    print("\n--- Topographic Features ---")
    for k, v in topo_features.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    main()
