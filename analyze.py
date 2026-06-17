"""
Nepal Traffic AI System - Main Analysis Pipeline
Optimized for Intel Iris Xe with OpenVINO acceleration
Data Sovereignty: 100% local processing
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import cv2
import numpy as np
import pandas as pd
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# Import dependencies
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    print("ultralytics not installed. Install with: pip install ultralytics")

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("easyocr not installed. Install with: pip install easyocr")

try:
    from openvino.runtime import Core
    OPENVINO_AVAILABLE = True
except ImportError:
    OPENVINO_AVAILABLE = False
    print("OpenVINO not installed. Install with: pip install openvino")

import config

# ============ LOGGING SETUP ============
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / f"traffic_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
                            encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)
logger.info("Nepal Traffic AI System starting...")


# ============ MODEL LOADER ============
class ModelLoader:
    """Handles YOLO model loading with OpenVINO optimization"""
    
    def __init__(self):
        self.model = None
        self.model_type = None
        self.ie = None
        
    def load_pytorch_model(self, model_path: str):
        """Load standard PyTorch YOLO model"""
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError("ultralytics not installed")
        
        logger.info(f"Loading PyTorch YOLO model from {model_path}")
        try:
            self.model = YOLO(model_path)
            self.model_type = "pytorch"
            self.model.to('cpu')
            logger.info("PyTorch model loaded successfully")
            return self.model
        except Exception as e:
            logger.error(f"Error loading PyTorch model: {e}")
            raise
    
    def load_openvino_model(self, model_path: str):
        """Load OpenVINO optimized model for Intel Iris Xe"""
        if not OPENVINO_AVAILABLE:
            logger.warning("OpenVINO not available, falling back to PyTorch")
            return self.load_pytorch_model(model_path)
        
        logger.info(f"Loading OpenVINO model from {model_path}")
        try:
            self.ie = Core()
            xml_file = str(model_path).replace('.pt', '.xml')
            
            if Path(xml_file).exists():
                logger.info(f"Loading IR model: {xml_file}")
                self.compiled_model = self.ie.compile_model(xml_file, config.DEVICE)
                self.model_type = "openvino"
                logger.info("OpenVINO model compiled successfully")
                return self.compiled_model
            else:
                logger.warning(f"IR model not found at {xml_file}, using PyTorch")
                return self.load_pytorch_model(model_path)
        except Exception as e:
            logger.error(f"Error loading OpenVINO model: {e}")
            logger.warning("Falling back to PyTorch")
            return self.load_pytorch_model(model_path)


# ============ VEHICLE DETECTOR ============
class VehicleDetector:
    """YOLO-based vehicle detection with Nepal-specific classes"""
    
    def __init__(self, model_path: str, use_openvino: bool = True):
        self.loader = ModelLoader()
        
        if use_openvino and OPENVINO_AVAILABLE:
            self.model = self.loader.load_openvino_model(model_path)
            self.model_type = "openvino"
        else:
            self.model = self.loader.load_pytorch_model(model_path)
            self.model_type = "pytorch"
    
    def detect(self, frame: np.ndarray) -> Tuple[List, np.ndarray]:
        """Detect vehicles in frame. Returns: (detections, annotated_frame)"""
        try:
            if self.model_type == "pytorch":
                results = self.model(frame, conf=config.CONF_THRESHOLD, iou=config.IOU_THRESHOLD, verbose=False)
                detections = []
                for result in results:
                    boxes = result.boxes.cpu().numpy()
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0]
                        conf = float(box.conf[0])
                        cls = int(box.cls[0])
                        detections.append({
                            'bbox': (int(x1), int(y1), int(x2), int(y2)),
                            'confidence': conf,
                            'class': cls,
                            'class_name': config.NEPAL_VEHICLE_CLASSES.get(cls, "unknown")
                        })
                return detections, frame
            else:
                logger.info("OpenVINO inference - implement based on IR model structure")
                return [], frame
        except Exception as e:
            logger.error(f"Detection error: {e}")
            return [], frame


# ============ LICENSE PLATE OCR ============
class PlateReader:
    """EasyOCR-based license plate recognition"""
    
    def __init__(self):
        if EASYOCR_AVAILABLE:
            logger.info("Initializing EasyOCR reader...")
            self.reader = easyocr.Reader(config.OCR_LANGUAGES, gpu=False)
        else:
            self.reader = None
            logger.warning("EasyOCR not available, plate reading disabled")
    
    def read_plate(self, crop: np.ndarray) -> Optional[str]:
        """Extract license plate text from cropped image"""
        if self.reader is None:
            return None
        try:
            results = self.reader.readtext(crop, detail=1)
            if results:
                text = " ".join([result[1] for result in results])
                confidence = np.mean([result[2] for result in results])
                if confidence > config.OCR_CONFIDENCE_THRESHOLD:
                    return text
            return None
        except Exception as e:
            logger.debug(f"OCR error: {e}")
            return None


# ============ VEHICLE TRACKER ============
class VehicleTracker:
    """Track vehicles across frames using IoU matching"""
    
    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.frame_count = 0
    
    def update(self, detections: List[Dict]) -> Dict:
        """Update tracks with new detections. Returns dict mapping detection index to track_id"""
        self.frame_count += 1
        tracking_result = {}
        
        for idx, det in enumerate(detections):
            matched_id = self._find_matching_track(det['bbox'])
            if matched_id is None:
                matched_id = self.next_id
                self.next_id += 1
            
            self.tracks[matched_id] = {
                'bbox': det['bbox'],
                'class': det['class'],
                'class_name': det['class_name'],
                'confidence': det['confidence'],
                'last_seen': self.frame_count,
                'plate_text': None,
                'violation_flag': False
            }
            tracking_result[idx] = matched_id
        
        self.tracks = {
            k: v for k, v in self.tracks.items()
            if self.frame_count - v['last_seen'] < config.MAX_AGE
        }
        return tracking_result
    
    def _find_matching_track(self, bbox: Tuple) -> Optional[int]:
        """Find best matching track using IoU"""
        best_iou = 0
        best_id = None
        for track_id, track_info in self.tracks.items():
            iou = self._compute_iou(bbox, track_info['bbox'])
            if iou > best_iou and iou > config.IOU_THRESHOLD_TRACK:
                best_iou = iou
                best_id = track_id
        return best_id
    
    @staticmethod
    def _compute_iou(box1: Tuple, box2: Tuple) -> float:
        """Compute Intersection over Union"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        inter_area = max(0, inter_x_max - inter_x_min) * max(0, inter_y_max - inter_y_min)
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        return inter_area / union_area if union_area > 0 else 0


# ============ VIOLATION DETECTOR ============
class ViolationDetector:
    """Detect traffic violations"""
    
    def __init__(self):
        self.violation_history = defaultdict(list)
    
    def check_violation(self, track_id: int, bbox: Tuple, frame_count: int) -> bool:
        """Check if vehicle violates stop zone rules"""
        if config.STOP_ZONE is None:
            return False
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        zone_x1, zone_y1 = config.STOP_ZONE[0]
        zone_x2, zone_y2 = config.STOP_ZONE[1]
        if zone_x1 <= center_x <= zone_x2 and zone_y1 <= center_y <= zone_y2:
            self.violation_history[track_id].append(frame_count)
            if len(self.violation_history[track_id]) > config.VIOLATION_DWELL_TIME * 30:
                return True
        return False


# ============ HUD OVERLAY ============
class HUDOverlay:
    """Render information on video frames"""
    
    @staticmethod
    def draw_detection(frame: np.ndarray, detection: Dict, track_id: int,
                       plate_text: Optional[str] = None, violation: bool = False) -> np.ndarray:
        """Draw bounding box and labels on frame"""
        x1, y1, x2, y2 = detection['bbox']
        color = config.COLOR_VIOLATION if violation else config.COLOR_BOX
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, config.FONT_THICKNESS)
        
        label_parts = []
        if config.SHOW_TRACK_IDS:
            label_parts.append(f"ID:{track_id}")
        label_parts.append(detection['class_name'])
        if config.SHOW_CONFIDENCES:
            label_parts.append(f"{detection['confidence']:.2f}")
        if config.SHOW_PLATE_TEXT and plate_text:
            label_parts.append(f"Plate:{plate_text}")
        label = " | ".join(label_parts)
        
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, config.FONT_THICKNESS)
        cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width + 5, y1), (0, 0, 0), -1)
        cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, config.COLOR_TEXT, config.FONT_THICKNESS)
        
        if violation and config.SHOW_VIOLATION_ALERTS:
            cv2.putText(frame, "!! VIOLATION", (x1, y2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, config.COLOR_VIOLATION, config.FONT_THICKNESS)
        return frame
    
    @staticmethod
    def draw_stop_zone(frame: np.ndarray) -> np.ndarray:
        """Draw stop zone boundary on frame"""
        if config.STOP_ZONE is not None:
            p1, p2 = config.STOP_ZONE
            cv2.rectangle(frame, p1, p2, (0, 255, 255), 2)
            cv2.putText(frame, "STOP ZONE", p1,
                        cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, (0, 255, 255), config.FONT_THICKNESS)
        return frame
    
    @staticmethod
    def draw_timestamp(frame: np.ndarray, frame_count: int, fps: float) -> np.ndarray:
        """Draw timestamp and FPS on frame"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        info_text = f"{timestamp} | Frame {frame_count} | FPS: {fps:.1f}"
        cv2.putText(frame, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE, config.COLOR_TEXT, config.FONT_THICKNESS)
        return frame


# ============ CSV LOGGER ============
class CSVLogger:
    """Log all detections to CSV for analysis"""
    
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(exist_ok=True)
        self.buffer = []
        # Write header if file doesn't exist
        if not self.csv_path.exists():
            pd.DataFrame(columns=[
                'frame', 'timestamp', 'track_id', 'class', 'confidence',
                'x1', 'y1', 'x2', 'y2', 'plate_text', 'violation'
            ]).to_csv(self.csv_path, index=False)
    
    def log_detection(self, frame_count: int, timestamp: str, track_id: int,
                      detection: Dict, plate_text: Optional[str] = None, violation: bool = False):
        """Add detection to log buffer"""
        self.buffer.append({
            'frame': frame_count,
            'timestamp': timestamp,
            'track_id': track_id,
            'class': detection['class_name'],
            'confidence': detection['confidence'],
            'x1': detection['bbox'][0],
            'y1': detection['bbox'][1],
            'x2': detection['bbox'][2],
            'y2': detection['bbox'][3],
            'plate_text': plate_text or 'N/A',
            'violation': violation
        })
    
    def flush(self):
        """Write buffer to CSV"""
        if self.buffer:
            df = pd.DataFrame(self.buffer)
            df.to_csv(self.csv_path, mode='a', header=False, index=False)
            logger.info(f"Logged {len(self.buffer)} detections to {self.csv_path}")
            self.buffer = []


# ============ MAIN PIPELINE ============
class TrafficAnalysisPipeline:
    """Complete end-to-end pipeline"""
    
    def __init__(self, model_path: str, video_path: str, output_path: str):
        logger.info("Initializing Traffic Analysis Pipeline...")
        self.video_path = Path(video_path)
        # Force .avi — MJPG codec requires AVI container
        self.output_path = Path(str(output_path).replace('.mp4', '.avi'))
        self.detector = VehicleDetector(model_path, use_openvino=config.USE_OPENVINO)
        self.tracker = VehicleTracker()
        self.violation_detector = ViolationDetector()
        self.plate_reader = PlateReader()
        self.csv_logger = CSVLogger(config.CSV_LOG)
        self.hud = HUDOverlay()
        logger.info("Pipeline initialized")
    
    def process_video(self):
        """Process video file end-to-end"""
        if not self.video_path.exists():
            logger.error(f"Video file not found: {self.video_path}")
            return
        
        logger.info(f"Opening video: {self.video_path}")
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            logger.error("Failed to open video")
            return
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Video properties: {width}x{height} @ {fps:.1f} fps, {total_frames} frames")
        
        # MJPG is built into OpenCV on every platform — no external codec needed
        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        out = cv2.VideoWriter(str(self.output_path), fourcc, fps, (width, height))
        
        if not out.isOpened():
            logger.error(f"Failed to create output video writer at {self.output_path}")
            logger.error("Codec MJPG failed. Try running: pip install opencv-python --upgrade")
            cap.release()
            return
        
        logger.info(f"Output video: {self.output_path}")
        
        frame_count = 0
        import time
        frame_times = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                start_time = time.time()
                
                # Skip frames if configured
                if config.SKIP_FRAMES > 0 and frame_count % (config.SKIP_FRAMES + 1) != 0:
                    out.write(frame)
                    continue
                
                # Resize frame if configured
                if config.TARGET_WIDTH > 0:
                    scale = config.TARGET_WIDTH / width
                    frame = cv2.resize(frame, (config.TARGET_WIDTH, int(height * scale)))
                
                # Run detection
                detections, _ = self.detector.detect(frame)
                
                # Update tracking
                tracking_result = self.tracker.update(detections)
                
                # Process each detection
                for det_idx, det in enumerate(detections):
                    track_id = tracking_result[det_idx]
                    
                    # Extract plate region and read OCR
                    x1, y1, x2, y2 = det['bbox']
                    plate_crop = frame[
                        max(0, y1 - 20):min(frame.shape[0], y2 + 20),
                        max(0, x1 - 20):min(frame.shape[1], x2 + 20)
                    ]
                    plate_text = self.plate_reader.read_plate(plate_crop) if config.USE_EASY_OCR else None
                    
                    # Check violations
                    violation = self.violation_detector.check_violation(track_id, det['bbox'], frame_count)
                    
                    # Update tracker info
                    self.tracker.tracks[track_id]['plate_text'] = plate_text
                    self.tracker.tracks[track_id]['violation_flag'] = violation
                    
                    # Log to CSV
                    self.csv_logger.log_detection(
                        frame_count, datetime.now().isoformat(), track_id, det, plate_text, violation)
                    
                    # Draw detection on frame
                    frame = self.hud.draw_detection(frame, det, track_id, plate_text, violation)
                
                # Draw overlays
                frame = self.hud.draw_stop_zone(frame)
                elapsed = time.time() - start_time
                frame = self.hud.draw_timestamp(frame, frame_count, 1.0 / (elapsed + 0.001))
                
                # Write annotated frame
                out.write(frame)
                
                frame_times.append(elapsed)
                if frame_count % 30 == 0:
                    avg_fps = 30 / (sum(frame_times[-30:]) + 0.001)
                    logger.info(f"Progress: {frame_count}/{total_frames} | {avg_fps:.1f} fps | Tracks: {len(self.tracker.tracks)}")
        
        except Exception as e:
            logger.error(f"Pipeline error: {e}", exc_info=True)
        
        finally:
            cap.release()
            out.release()
            self.csv_logger.flush()
            logger.info(f"Output saved: {self.output_path}")
            logger.info(f"Logs saved: {config.CSV_LOG}")


# ============ ENTRY POINT ============
if __name__ == "__main__":
    if not ULTRALYTICS_AVAILABLE:
        logger.error("ultralytics required. Run: pip install ultralytics")
        exit(1)
    
    # Setup model path — auto-download if missing
    model_path = config.MODELS_DIR / config.YOLO_MODEL
    if not model_path.exists():
        logger.warning(f"Model not found: {model_path}")
        logger.info("Downloading default YOLOv8n model...")
        _model = YOLO('yolov8n.pt')
        model_path.parent.mkdir(exist_ok=True)
    
    # Find input video
    input_video = None
    for ext in ['.mp4', '.MP4', '.mov', '.MOV', '.avi', '.mkv']:
        candidates = list(config.INPUT_DIR.glob(f'*{ext}'))
        if candidates:
            input_video = candidates[0]
            break
    
    if input_video is None:
        logger.error(f"No video found in {config.INPUT_DIR}")
        logger.info("Add a video file to the input/ folder and run again")
        exit(1)
    
    logger.info(f"Processing: {input_video}")
    
    pipeline = TrafficAnalysisPipeline(
        model_path=str(model_path),
        video_path=str(input_video),
        output_path=str(config.OUTPUT_DIR / "annotated_traffic.mp4")
    )
    pipeline.process_video()
    
    logger.info("Pipeline complete! Check the output/ folder for your annotated video.")