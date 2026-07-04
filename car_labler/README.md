# Car Label Auto-Labeling

This project uses Roboflow to generate YOLO-format labels for a small batch of images.

## Setup

1. Install dependencies:
   ```bash
   pip install opencv-python roboflow
   ```
2. Set the required environment variables:
   ```bash
   set ROBOFLOW_API_KEY=your_api_key
   set ROBOFLOW_PROJECT_ID=car_light_damage_detection
   set ROBOFLOW_MODEL_VERSION=2
   set ROBOFLOW_CONFIDENCE=30
   set MAX_IMAGES=5
   ```
3. Run the script:
   ```bash
   python autolabel.py
   ```

## Notes

- The script only processes a small number of images by default to reduce API usage.
- Labels are written to the `labels` folder.
- The API key is not stored in the repository; use environment variables instead.
