import requests
import json

def get_soil_data(lon: float, lat: float) -> dict:
    """
    Retrieves a comprehensive set of soil data from the ISRIC SoilGrids API
    for a given longitude and latitude and returns it as a well-structured dictionary.

    Args:
        lon (float): The longitude of the point.
        lat (float): The latitude of the point.

    Returns:
        dict: A structured dictionary containing soil data by depth, or an
              error message if the request fails.
    """
    base_url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    
    properties = [
        "clay", "phh2o", "sand", "silt", "soc", "wv0033"
    ]
    depths = [
        "0-5cm", "30-60cm", "100-200cm"
    ]
    values = [
        "mean"
    ]

    try:
        params = {
            "lon": lon,
            "lat": lat,
            "property": properties,
            "depth": depths,
            "value": values
        }
        
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        
        data = response.json()
        
        if "properties" in data and "layers" in data["properties"]:
            layers = data["properties"]["layers"]
            structured_data = {}
            
            for layer in layers:
                prop_name = layer["name"]
                
                # Check if the layer has depths and iterate through them
                if "depths" in layer and len(layer["depths"]) > 0:
                    for depth_info in layer["depths"]:
                        depth_label = depth_info["label"]
                        mean_value = depth_info["values"].get("mean")
                        
                        if depth_label not in structured_data:
                            structured_data[depth_label] = {}
                        
                        structured_data[depth_label][prop_name] = mean_value
            
            return structured_data
        else:
            return {"error": "Invalid API response format."}

    except requests.exceptions.RequestException as e:
        return {"error": f"Failed to retrieve data from the API: {e}"}
    except Exception as e:
        return {"error": f"An unexpected error occurred: {e}"}

def main():

    sample_lon = 48.20817
    sample_lat = 16.37381

    print(f"\nRetrieving soil data for coordinates: Lon={sample_lon}, Lat={sample_lat}")
    soil_data = get_soil_data(sample_lon, sample_lat)
    
    if "error" in soil_data:
        print(f"Error: {soil_data['error']}")
    else:
        print("\n--- Structured Soil Data Retrieved Successfully ---")
        for depth_label, properties in soil_data.items():
            for prop_name, value in properties.items():
                # Assign values to variables for explicit storage before printing
                property_name = prop_name
                property_value = value
                print(f"{depth_label}: {property_name}: {property_value}")
        print("\n---------------------------------------------------")
        print("\nTest successful: Soil data was retrieved for the provided coordinates.")

if __name__ == "__main__":
    main()
