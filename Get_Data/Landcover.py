import numpy as np
import rasterio
from rasterio.mask import mask
from shapely.geometry import Polygon
import geopandas as gpd
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# Path to your local CORINE Land Cover raster
CLC_LOCAL_PATH = os.path.join(os.path.dirname(__file__), "data", "CLC2018.tif")

# Mapping of CLC codes to human-readable class names (partial list – extend if needed)
CLC_CLASSES = {
    0: "No data / outside area",
    1: "Continuous urban fabric",
    2: "Discontinuous urban fabric",
    3: "Industrial or commercial units",
    4: "Road and rail networks and associated land",
    5: "Port areas",
    6: "Airports",
    7: "Mineral extraction sites",
    8: "Dump sites",
    9: "Construction sites",
    10: "Green urban areas",
    11: "Sport and leisure facilities",

    12: "Non-irrigated arable land",
    13: "Permanently irrigated land",
    14: "Rice fields",
    15: "Vineyards",
    16: "Fruit trees and berry plantations",
    17: "Olive groves",
    18: "Pastures",
    19: "Annual crops associated with permanent crops",
    20: "Complex cultivation patterns",
    21: "Agriculture with natural vegetation",
    22: "Agro-forestry areas",

    23: "Broad-leaved forest",
    24: "Coniferous forest",
    25: "Mixed forest",
    26: "Natural grasslands",
    27: "Moors and heathland",
    28: "Sclerophyllous vegetation",
    29: "Transitional woodland-shrub",

    30: "Beaches, dunes, sands",
    31: "Bare rocks",
    32: "Sparsely vegetated areas",
    33: "Burnt areas",
    34: "Glaciers and perpetual snow",

    35: "Inland marshes",
    36: "Peat bogs",
    37: "Salt marshes",
    38: "Salines",
    39: "Intertidal flats",

    40: "Water courses",
    41: "Water bodies",
    42: "Coastal lagoons",
    43: "Estuaries",
    44: "Sea and ocean",
}



def get_landcover_percentages(polygon: Polygon) -> dict:
    """
    Returns landcover class percentages inside a polygon.

    Args:
        polygon (Polygon): Shapely polygon in EPSG:4326 (lat/lon).

    Returns:
        dict: { "Class Name": percentage, ... }
    """
    try:
        with rasterio.open(CLC_LOCAL_PATH) as src:
            # Reproject polygon to raster CRS
            gdf = gpd.GeoDataFrame(index=[0], crs="EPSG:4326", geometry=[polygon])
            gdf = gdf.to_crs(src.crs)

            # Mask raster by polygon
            out_image, _ = mask(src, gdf.geometry, crop=True)
            band = out_image[0]

            # Remove nodata
            if src.nodata is not None:
                band = band[band != src.nodata]

            if band.size == 0:
                return {}

            unique, counts = np.unique(band, return_counts=True)
            total = counts.sum()

            percentages = {}
            for value, count in zip(unique, counts):
                class_name = CLC_CLASSES.get(int(value), f"Unknown class {int(value)}")
                percentages[class_name] = round((count / total) * 100, 2)

            return percentages

    except Exception as e:
        print(f"Error: {e}")
        return {}


if __name__ == "__main__":
    # Example polygon in Germany (EPSG:4326, lat/lon)
    test_polygon_coords = [
        (9.73, 52.38),
        (9.75, 52.38),
        (9.75, 52.40),
        (9.73, 52.40),
        (9.73, 52.38)
    ]
    test_polygon = Polygon(test_polygon_coords)

    print("Computing landcover composition...")
    results = get_landcover_percentages(test_polygon)

    if results:
        print("\nLandcover percentages:")
        for cls, pct in results.items():
            print(f"- {cls}: {pct}%")
    else:
        print("No valid data for this polygon.")
