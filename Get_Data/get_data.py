import ee
import requests
import rasterio
from rasterio.transform import rowcol
# Initialize Earth Engine (only once in your script)
ee.Initialize()


def get_flood_risk_from_geotiff(geotiff_path, lat, lon):
    """
    Given a path to a flood risk GeoTIFF and a coordinate (lat, lon),
    return the flood risk value at that location.
    """
    with rasterio.open(geotiff_path) as dataset:
        # Convert geographic coordinates to raster row/column
        row, col = rowcol(dataset.transform, lon, lat)

        # Read the raster value at the specified row/col
        value = dataset.read(1)[row, col]  # Assumes single-band GeoTIFF

        return value
    
def get_landcover_percentage(lat, lon, size=500):
    """
    Get the percentage of each land cover type around a point (lat, lon) within a square of 'size' meters.
    """
    # Define a square region around the point
    region = ee.Geometry.Point([lon, lat]).buffer(size/2).bounds()

    # Load CORINE Land Cover 2018 dataset
    clc = ee.Image('COPERNICUS/CORINE/V20/100m/2018').select('landcover')

    # Clip the region
    clipped = clc.clip(region)

    # Create a frequency histogram of land cover types
    hist = clipped.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=region,
        scale=100,
        maxPixels=1e8
    )

    hist_dict = hist.get('landcover').getInfo()

    # Total number of pixels
    total_pixels = sum(hist_dict.values())

    # Calculate percentage for each class
    percentages = {str(k): (v / total_pixels) * 100 for k, v in hist_dict.items()}

    return percentages


