import cdsapi
import xarray as xr
import os
from datetime import datetime, timedelta

def get_discharge(lat, lon, start_date, end_date, output_nc='discharge.nc'):

    try:
        client = cdsapi.Client()
    except Exception as e:
        raise RuntimeError("CDSAPI client error: ensure your ~/.cdsapirc exists and uses "
                           "'https://ewds.climate.copernicus.eu/api' URL.") from e

    # Correctly parse the date range to get all days
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    date_list = [start + timedelta(days=x) for x in range(0, (end - start).days + 1)]

    request = {
        'hydrological_model': ['lisflood'],
        'product_type': ['consolidated'],
        'variable': ['river_discharge'],  
        'system_version': ['version_4_0'],
        'date': [d.strftime('%Y-%m-%d') for d in date_list],
        'area': [lat + 0.05, lon - 0.05, lat - 0.05, lon + 0.05],
        'data_format': 'netcdf'
    }

    client.retrieve('cems-glofas-historical', request, output_nc)
    ds = xr.open_dataset(output_nc)
    return ds['river_discharge']

def main():
    # Example point: near Valencia, Spain
    lat, lon = 39.47, -0.38
    start, end = '2024-08-01', '2024-08-03'
    da = get_discharge(lat, lon, start, end, output_nc='valencia.nc')
    print(da)

    if da.size > 0:
        t0 = da.time.values[0]
        sample = da.isel(time=0, latitude=0, longitude=0).values
        print(f"Sample discharge on {t0}: {float(sample):.2f} m³/s")

if __name__ == '__main__':
    main()