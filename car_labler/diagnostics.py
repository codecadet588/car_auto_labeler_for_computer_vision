import os
from roboflow import Roboflow

API_KEY = "ENTER_YOUR_ROBOFLOW_API_KEY_HERE"  # Replace with your actual Roboflow API key
PROJECT_ID = "car_light_damage_detection"

rf = Roboflow(api_key=API_KEY)
project = rf.workspace().project(PROJECT_ID)

print("Available versions:")
try:
    versions = project.versions()
    for v in versions:
        print(f"  - Version {v.version}")
except Exception as e:
    print(f"Error listing versions: {e}")