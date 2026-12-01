import csv
import os

def count_targets_in_csv():
    """
    Reads a CSV file, counts the occurrences of 'True' and 'False' 
    in a user-specified column, and prints the results.

    Note: This script considers 'true', 'True', 'TRUE', etc., as True, 
    and similarly for False, ignoring case.
    """
    
    # --- Sample Data for Quick Testing ---
    # Create a file named 'sample_data.csv' with this content:
    # ID,Name,Is_Target
    # 1,Alice,True
    # 2,Bob,False
    # 3,Charlie,TRUE
    # 4,Dana,false
    # 5,Eve,Maybe
    # 6,Frank,True
    # 7,Grace,False
    # 8,Heidi,true
    # -------------------------------------
    
    file_path = input("Enter the path to the CSV file (e.g., sample_data.csv): ")
    if not os.path.exists(file_path):
        print(f"\n[Error] File not found at path: {file_path}")
        return

    try:
        # Open the CSV file
        with open(file_path, mode='r', newline='', encoding='utf-8') as csvfile:
            # Use DictReader to read data as dictionaries, allowing access by column name
            reader = csv.DictReader(csvfile)
            
            # Check if there are any fields/columns
            if not reader.fieldnames:
                print("\n[Error] The CSV file appears to be empty or improperly formatted (no header row).")
                return

            # Display available columns to the user
            print("\nAvailable columns (Fieldnames):")
            print(", ".join(reader.fieldnames))
            
            target_column = input("\nEnter the name of the column to check for 'True'/'False': ").strip()

            # Validate if the entered column name exists
            if target_column not in reader.fieldnames:
                print(f"\n[Error] Column '{target_column}' not found in the CSV file header.")
                return

            # Initialize counters
            true_count = 0
            false_count = 0
            other_count = 0

            # Iterate through each row in the CSV
            for row in reader:
                # Get the value from the specified column
                value = row.get(target_column, '').strip().lower()
                
                # Check and count the values
                if value in ['true', 't', '1']:
                    true_count += 1
                elif value in ['false', 'f', '0']:
                    false_count += 1
                else:
                    # Count non-boolean or empty values separately
                    other_count += 1

            # --- Display Results ---
            print("\n--- Target Analysis Results ---")
            print(f"Source File: {file_path}")
            print(f"Target Column: {target_column}")
            print("-" * 35)
            print(f"✅ True Targets Count: {true_count}")
            print(f"❌ False Targets Count: {false_count}")
            print(f"❓ Other/Missing Values: {other_count}")
            print("-" * 35)
            print(f"Total Rows Processed: {true_count + false_count + other_count}")
            
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

# Run the function when the script is executed
if __name__ == "__main__":
    count_targets_in_csv()
