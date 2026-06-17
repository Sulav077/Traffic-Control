"""
Nepal Traffic AI System - Test & Verification Script
Quick verification that all components are working
"""

import os
import sys
from pathlib import Path
import time
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


def test_imports():
    """Test all required imports"""
    logger.info("\n" + "="*70)
    logger.info("TEST 1: Checking Python Dependencies")
    logger.info("="*70)
    
    required_packages = {
        'torch': 'PyTorch',
        'ultralytics': 'YOLOv8',
        'cv2': 'OpenCV',
        'easyocr': 'EasyOCR',
        'openvino.runtime': 'OpenVINO',
        'pandas': 'Pandas',
        'numpy': 'NumPy'
    }
    
    all_ok = True
    for package, name in required_packages.items():
        try:
            __import__(package)
            logger.info(f"  ✅ {name:20} installed")
        except ImportError:
            logger.error(f"  ❌ {name:20} NOT INSTALLED")
            all_ok = False
    
    if all_ok:
        logger.info("\n✅ All dependencies installed!")
        return True
    else:
        logger.error("\n❌ Missing dependencies. Run: python install.bat")
        return False


def test_directories():
    """Test directory structure"""
    logger.info("\n" + "="*70)
    logger.info("TEST 2: Checking Directory Structure")
    logger.info("="*70)
    
    required_dirs = {
        config.INPUT_DIR: "Input videos",
        config.OUTPUT_DIR: "Output videos",
        config.LOGS_DIR: "CSV logs",
        config.MODELS_DIR: "Model files"
    }
    
    all_ok = True
    for dir_path, description in required_dirs.items():
        if dir_path.exists():
            logger.info(f"  ✅ {description:20} {dir_path}")
        else:
            logger.warning(f"  ⚠️  {description:20} needs to be created")
            dir_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"      Created: {dir_path}")
    
    logger.info("\n✅ Directory structure ready!")
    return True


def test_pytorch():
    """Test PyTorch and GPU detection"""
    logger.info("\n" + "="*70)
    logger.info("TEST 3: PyTorch & Hardware Detection")
    logger.info("="*70)
    
    try:
        import torch
        
        logger.info(f"  PyTorch version: {torch.__version__}")
        logger.info(f"  CUDA available: {torch.cuda.is_available()}")
        logger.info(f"  Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
        
        if torch.cuda.is_available():
            logger.info(f"  GPU Name: {torch.cuda.get_device_name(0)}")
            logger.info(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
        
        logger.info("\n✅ PyTorch working correctly!")
        return True
    
    except Exception as e:
        logger.error(f"❌ PyTorch error: {e}")
        return False


def test_yolo():
    """Test YOLOv8 model loading"""
    logger.info("\n" + "="*70)
    logger.info("TEST 4: YOLOv8 Model Loading")
    logger.info("="*70)
    
    try:
        from ultralytics import YOLO
        
        logger.info("  Loading YOLOv8n model...")
        start = time.time()
        
        model = YOLO('yolov8n.pt')
        
        elapsed = time.time() - start
        logger.info(f"  ✅ Model loaded in {elapsed:.1f}s")
        
        # Test inference on dummy image
        import numpy as np
        logger.info("  Running test inference...")
        
        dummy_image = np.zeros((640, 640, 3), dtype=np.uint8)
        start = time.time()
        results = model(dummy_image, verbose=False)
        elapsed = time.time() - start
        
        logger.info(f"  ✅ Inference completed in {elapsed*1000:.1f}ms")
        logger.info(f"     Expected: 100-200ms on CPU, 10-50ms on GPU")
        
        return True
    
    except Exception as e:
        logger.error(f"❌ YOLOv8 error: {e}")
        return False


def test_openvino():
    """Test OpenVINO setup"""
    logger.info("\n" + "="*70)
    logger.info("TEST 5: OpenVINO (Intel Iris Xe Acceleration)")
    logger.info("="*70)
    
    try:
        from openvino.runtime import Core
        
        ie = Core()
        logger.info("  ✅ OpenVINO Runtime initialized")
        
        available_devices = ie.available_devices
        logger.info(f"  Available devices: {available_devices}")
        
        logger.info(f"  ℹ️  For Intel Iris Xe acceleration:")
        logger.info(f"      1. Convert model: python scripts/convert_to_openvino.py")
        logger.info(f"      2. Set in config.py: USE_OPENVINO = True")
        logger.info(f"      3. Run: python analyze.py")
        
        return True
    
    except Exception as e:
        logger.error(f"❌ OpenVINO error: {e}")
        logger.info("  Install with: pip install openvino openvino-dev")
        return False


def test_easyocr():
    """Test EasyOCR setup"""
    logger.info("\n" + "="*70)
    logger.info("TEST 6: EasyOCR (License Plate Recognition)")
    logger.info("="*70)
    
    try:
        import easyocr
        
        logger.info("  Initializing EasyOCR reader...")
        logger.info("  ℹ️  First run will download ~100MB of models...")
        
        start = time.time()
        reader = easyocr.Reader(['en'], gpu=False)  # CPU only
        elapsed = time.time() - start
        
        logger.info(f"  ✅ EasyOCR initialized in {elapsed:.1f}s")
        
        return True
    
    except Exception as e:
        logger.error(f"❌ EasyOCR error: {e}")
        return False


def test_video_formats():
    """Check for sample videos"""
    logger.info("\n" + "="*70)
    logger.info("TEST 7: Video Files")
    logger.info("="*70)
    
    video_extensions = ['.mp4', '.mov', '.avi', '.mkv', '.webm']
    videos = []
    
    for ext in video_extensions:
        videos.extend(config.INPUT_DIR.glob(f'*{ext}'))
    
    if videos:
        logger.info(f"  Found {len(videos)} video file(s):")
        for video in videos:
            size_mb = video.stat().st_size / (1024**2)
            logger.info(f"    - {video.name} ({size_mb:.1f} MB)")
        logger.info("\n✅ Ready to process videos!")
        return True
    else:
        logger.warning(f"  No videos found in {config.INPUT_DIR}")
        logger.info("  Add a video file to input/ folder first")
        logger.info("  Supported formats: MP4, MOV, AVI, MKV, WebM")
        logger.info("  To convert MOV to MP4: python scripts/video_converter.py -i input/video.mov")
        return False


def test_config():
    """Display configuration"""
    logger.info("\n" + "="*70)
    logger.info("TEST 8: Configuration Summary")
    logger.info("="*70)
    
    logger.info(f"  Model: {config.YOLO_MODEL}")
    logger.info(f"  Use OpenVINO: {config.USE_OPENVINO}")
    logger.info(f"  Confidence threshold: {config.CONF_THRESHOLD}")
    logger.info(f"  Vehicle classes: {len(config.NEPAL_VEHICLE_CLASSES)}")
    logger.info(f"  Target FPS: {config.TARGET_FPS}")
    logger.info(f"  Target resolution: {config.TARGET_WIDTH}")
    
    logger.info("\n✅ Configuration loaded!")
    return True


def main():
    """Run all tests"""
    logger.info("\n")
    logger.info("╔" + "="*68 + "╗")
    logger.info("║" + " "*15 + "NEPAL TRAFFIC AI - SYSTEM TEST" + " "*22 + "║")
    logger.info("╚" + "="*68 + "╝")
    
    tests = [
        ("Imports", test_imports),
        ("Directories", test_directories),
        ("PyTorch", test_pytorch),
        ("YOLOv8", test_yolo),
        ("OpenVINO", test_openvino),
        ("EasyOCR", test_easyocr),
        ("Videos", test_video_formats),
        ("Config", test_config),
    ]
    
    results = {}
    for name, test_func in tests:
        try:
            results[name] = test_func()
        except Exception as e:
            logger.error(f"❌ Test failed with exception: {e}")
            results[name] = False
    
    # Summary
    logger.info("\n" + "="*70)
    logger.info("SUMMARY")
    logger.info("="*70)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        logger.info(f"  {status:10} {name}")
    
    logger.info(f"\nResult: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("\n" + "="*70)
        logger.info("✅ SYSTEM READY FOR DEPLOYMENT!")
        logger.info("="*70)
        logger.info("\nNext steps:")
        logger.info("  1. Add video to input/ folder")
        logger.info("  2. Run: python analyze.py")
        logger.info("  3. Check output/ for results")
        logger.info("")
        return 0
    else:
        logger.info("\n" + "="*70)
        logger.info("⚠️  SOME TESTS FAILED")
        logger.info("="*70)
        logger.info("\nFix the errors above and try again")
        logger.info("For help: See README.md #troubleshooting")
        logger.info("")
        return 1


if __name__ == '__main__':
    sys.exit(main())
