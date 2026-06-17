"""
Nepal Traffic AI System - Configuration
Data Sovereignty Compliant - All processing runs locally in Nepal
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
INPUT_DIR = PROJECT_ROOT / "input"
OUTPUT_DIR = PROJECT_ROOT / "output"
LOGS_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"

# Create directories if they don't exist
for dir_path in [INPUT_DIR, OUTPUT_DIR, LOGS_DIR, MODELS_DIR]:
    dir_path.mkdir(exist_ok=True)

# ============ MODEL CONFIGURATION ============
# YOLOv8 Nano - fastest and smallest for CPU deployment
YOLO_MODEL = "yolov8n.pt"  # Placeholder, will be fine-tuned
OPENVINO_MODEL = "nepal_traffic"  # Will convert to IR format

# Nepal-specific vehicle classes (9 classes)
NEPAL_VEHICLE_CLASSES = {
    0: "car/SUV",
    1: "motorcycle/scooter",
    2: "tempo/Vikram",
    3: "micro-bus",
    4: "Sajha/city-bus",
    5: "truck",
    6: "e-rickshaw",
    7: "bicycle/pushcart",
    8: "person"  # For safety monitoring
}

# ============ INFERENCE CONFIGURATION ============
# Hardware acceleration options
USE_OPENVINO = True  # Set to True to enable OpenVINO for Intel Iris Xe
DEVICE = "CPU"  # "CPU", "GPU" (for future), "MYRIAD" (for VPU)
FP_PRECISION = "FP32"  # "FP32", "FP16", "INT8"

# YOLO inference settings
CONF_THRESHOLD = 0.5  # Confidence threshold for detections
IOU_THRESHOLD = 0.45  # IoU threshold for NMS
MAX_DETECTIONS = 300  # Max detections per image

# DeepSORT tracking
TRACKER_TYPE = "deepSort"  # Ultralytics tracking
MAX_AGE = 30  # Frames to keep track alive without detections
MIN_HITS = 3  # Frames needed before track is confirmed
IOU_THRESHOLD_TRACK = 0.1  # IoU threshold for track association

# ============ OCR CONFIGURATION ============
USE_EASY_OCR = True
OCR_LANGUAGES = ["en"]  # English for Nepali plates (Roman numerals)
OCR_CONFIDENCE_THRESHOLD = 0.5
PLATE_DETECTION_CONFIDENCE = 0.6

# ============ VIDEO PROCESSING ============
INPUT_VIDEO = "input/traffic.mp4"  # Can be MP4, MOV, AVI, etc.
OUTPUT_VIDEO = "output/annotated_traffic.mp4"
CSV_LOG = "logs/traffic_log.csv"

# Processing parameters
TARGET_FPS = 30  # Output video FPS
TARGET_WIDTH = 1280  # Resize width (maintains aspect ratio)
SKIP_FRAMES = 0  # Process every Nth frame (0 = all frames)

# ============ VIOLATION DETECTION ============
# Stop zone coordinates (pixel-based, normalize to your video)
# Format: [(x1, y1), (x2, y2)] - top-left and bottom-right corners
STOP_ZONE = None  # Will be configured per camera during deployment
VIOLATION_DWELL_TIME = 2.0  # Seconds to trigger stop-line violation

# ============ OUTPUT CONFIGURATION ============
# HUD overlay
SHOW_CONFIDENCES = True
SHOW_TRACK_IDS = True
SHOW_PLATE_TEXT = True
SHOW_VIOLATION_ALERTS = True

# Color scheme (BGR format)
COLOR_BOX = (0, 255, 0)  # Green bounding box
COLOR_VIOLATION = (0, 0, 255)  # Red violation warning
COLOR_TEXT = (255, 255, 255)  # White text
COLOR_TRACK_ID = (255, 0, 0)  # Blue track ID

# Font settings
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# ============ LOGGING ============
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
LOG_TO_FILE = True
VERBOSE_TRACKING = False  # Detailed track logs

# ============ PERFORMANCE TUNING ============
# For i7-1255U: typical speeds are 3-6 fps on CPU, 10-15 fps with OpenVINO
BATCH_SIZE = 1  # Keep at 1 for real-time streaming
NUM_WORKERS = 0  # 0 for CPU, increase for GPU

# ============ DATA SOVEREIGNTY RULES ============
"""
CRITICAL - All processing must remain local in Nepal:
✓ Raw CCTV footage → stays in Nepal, never uploaded
✓ License plate database → stays in Nepal
✓ Live inference → runs on local government server
✓ Violation logs → stored locally (encrypted if needed)
✓ Model weights file (.pt) → safe to move, contains no personal data
✓ Training on public/anonymised data → cloud is fine (e.g., Colab)
✗ Never stream raw video to cloud
✗ Never store real plate data in cloud
✗ Never upload live inference results
"""

# ============ DEPLOYMENT CHECKLIST ============
"""
Before production deployment to Nepal government servers:
- [ ] Test on at least 5 different camera angles/intersections
- [ ] Validate accuracy on Nepali vehicles (custom dataset)
- [ ] Blur all citizen faces and license plates in test outputs
- [ ] Encrypt violation logs at rest
- [ ] Set up local backup system for all footage
- [ ] Document camera calibration parameters
- [ ] Create incident response protocol for false alerts
- [ ] Train police/traffic officers on system interpretation
- [ ] Set up secure API for authorized access to violation data
- [ ] Establish data retention policy (recommend 30-90 days)
"""
