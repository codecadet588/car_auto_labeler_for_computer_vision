# Car Label Auto-Labeling

Automatically generate YOLO-format labels for car images using the Roboflow inference API.
This project is designed for small-scale auto-labeling while limiting API usage by processing only a configurable number of images.

## Getting Started

### Prerequisites

Install the required dependencies:

```bash
pip install opencv-python roboflow
```

### Configuration

Set the following environment variables before running the script:

```bash
set ROBOFLOW_API_KEY=your_api_key
set ROBOFLOW_PROJECT_ID=car_light_damage_detection
set ROBOFLOW_MODEL_VERSION=2
set ROBOFLOW_CONFIDENCE=30
set MAX_IMAGES=5
```

## Usage

Run the labeling script:

```bash
python autolabel.py
```

Generated YOLO label files will be saved in the `labels` directory.


- By default, the script processes only a limited number of images to reduce Roboflow API usage.
- The number of processed images can be controlled using the `MAX_IMAGES` environment variable.
- Keep your Roboflow API key private. It is loaded from environment variables and should not be committed to the repository.
