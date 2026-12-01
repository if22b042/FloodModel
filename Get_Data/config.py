# config.py
import os

# Set the OPENMETEO_API_KEY environment variable instead of hardcoding it.
OPENMETEO_API_KEY = os.environ.get("OPENMETEO_API_KEY", "")
