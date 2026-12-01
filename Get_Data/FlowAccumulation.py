import ee
import requests

ee.Initialize(project="utopian-caldron-419513")

def get_basin(longitude, latitude, level=6):
    basins = ee.FeatureCollection(f"WWF/HydroATLAS/v1/Basins/level0{level}")
    point = ee.Geometry.Point(longitude, latitude)
    return basins.filterBounds(point).first()


def get_flow_accumulation(basin_feature):
    """Return the EE image clipped to the basin."""
    flow_acc = ee.Image("WWF/HydroSHEDS/15ACC").clip(basin_feature.geometry())
    return flow_acc

def download_flow_accumulation(flow_acc_img, filename="flow_acc.tif"):
    """Download EE image as local GeoTIFF and return local path."""
    url = flow_acc_img.getDownloadURL({
        "region": flow_acc_img.geometry().bounds().getInfo()["coordinates"],
        "scale": 500,
        "format": "GEO_TIFF"
    })
    print(f"Downloading flow accumulation raster from: {url}")

    response = requests.get(url, stream=True)
    with open(filename, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"Saved locally as {filename}")
    return filename

def main():
    # Example: Ticino basin
    longitude, latitude = 8.5, 45.7
    basin = get_basin(longitude, latitude)

    flow_acc = get_flow_accumulation(basin)
    download_flow_accumulation(flow_acc, filename="ticino_flow_acc.tif")
