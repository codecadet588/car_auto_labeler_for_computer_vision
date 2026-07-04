import os
import sys
import cv2
from roboflow import Roboflow

# ==========================================
# 1. CONFIGURATION
# ==========================================
API_KEY = os.getenv("ROBOFLOW_API_KEY", "")
PROJECT_ID = os.getenv("ROBOFLOW_PROJECT_ID", "car_light_damage_detection")
MODEL_VERSION = int(os.getenv("ROBOFLOW_MODEL_VERSION", "2"))
CONFIDENCE = int(os.getenv("ROBOFLOW_CONFIDENCE", "30"))
MAX_IMAGES = int(os.getenv("MAX_IMAGES", "5"))
SKIP_EXISTING = os.getenv("SKIP_EXISTING", "true").lower() == "true"

IMAGE_FOLDER = "./images"
LABEL_FOLDER = "./labels"

os.makedirs(LABEL_FOLDER, exist_ok=True)

# ==========================================
# 2. CONNECT TO ROBOFLOW
# ==========================================
if not API_KEY:
    print("Missing ROBOFLOW_API_KEY. Set it as an environment variable before running this script.")
    sys.exit(1)

try:
    rf = Roboflow(api_key=API_KEY)
    project = rf.workspace().project(PROJECT_ID)
    version = project.version(MODEL_VERSION)
    model = getattr(version, "model", None)

    if model is None:
        raise RuntimeError(
            "Roboflow did not return a usable model object. Check your project ID, model version, and API access."
        )
except Exception as exc:
    print(f"Unable to load Roboflow model: {exc}")
    sys.exit(1)

print("🤖 Model loaded. Starting a short auto-label run to avoid unnecessary credit use...")

# ==========================================
# 3. LOOP THROUGH A SMALL NUMBER OF IMAGES
# ==========================================
image_files = [f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
image_files = sorted(image_files)[:MAX_IMAGES]

for image_name in image_files:
    image_path = os.path.join(IMAGE_FOLDER, image_name)
    label_file_name = os.path.splitext(image_name)[0] + ".txt"
    label_path = os.path.join(LABEL_FOLDER, label_file_name)

    if SKIP_EXISTING and os.path.exists(label_path):
        print(f"Skipping {image_name}: labels already exist.")
        continue

    print(f"Processing: {image_name}...")

    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not read image: {image_path}")
        continue

    height, width, _ = img.shape

    try:
        predictions = model.predict(image_path, confidence=CONFIDENCE).json()
    except Exception as exc:
        print(f"Prediction failed for {image_name}: {exc}")
        continue

    with open(label_path, "w", encoding="utf-8") as f:
        for pred in predictions.get("predictions", []):
            x_center = pred["x"] / width
            y_center = pred["y"] / height
            box_width = pred["width"] / width
            box_height = pred["height"] / height
            class_id = 0
            f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n")

print(f"🎉 Finished! Generated labels for up to {MAX_IMAGES} images. Check the 'labels' folder.")
