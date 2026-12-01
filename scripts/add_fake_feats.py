import pandas as pd

# Paths
fake_features_path = "features_fake/fake_flood_events_features.csv"
cleaned_features_path = "features/flood_events_features_cleaned.csv"

# Load both
fake_df = pd.read_csv(fake_features_path)
cleaned_df = pd.read_csv(cleaned_features_path)

# Put fake features on top
combined_df = pd.concat([fake_df, cleaned_df], ignore_index=True)

# Save back to the cleaned file
combined_df.to_csv(cleaned_features_path, index=False)

print(f"✅ Appended {len(fake_df)} rows on top of existing {len(cleaned_df)} rows.")
