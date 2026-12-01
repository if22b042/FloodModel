import pandas as pd

def xlsx_to_dict(file_path):
    # Load the Excel file into a DataFrame
    df = pd.read_excel(file_path)
    
    # Convert the DataFrame to a dictionary
    data_dict = df.to_dict(orient='list')
    
    return data_dict

# Example usage:
file_path = 'emdat_data.xlsx'  # Replace with the path to your .xlsx file
data = xlsx_to_dict(file_path)

print(data)
