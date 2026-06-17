"""
Nepal Traffic AI System - Phase 2: Local Fine-tuning on Nepali Data
Run this locally to adapt the pre-trained model to Nepal-specific vehicles
Data Sovereignty: Trains on local/anonymised Nepali data only
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime
import argparse

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"phase2_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    ]
)
logger = logging.getLogger(__name__)

# Check dependencies
try:
    from ultralytics import YOLO
    import yaml
    import numpy as np
except ImportError as e:
    logger.error(f"Missing dependency: {e}")
    logger.info("Install with: pip install -r requirements.txt")
    sys.exit(1)


class Phase2TrainingPipeline:
    """Fine-tune YOLOv8n on Nepal-specific vehicle dataset"""
    
    def __init__(self, base_model: str, dataset_yaml: str, output_dir: str = None):
        """
        Initialize Phase 2 training
        
        Args:
            base_model: Path to pretrained model (yolov8n.pt from Phase 1)
            dataset_yaml: Path to dataset configuration YAML
            output_dir: Output directory for trained models
        """
        self.base_model = Path(base_model)
        self.dataset_yaml = Path(dataset_yaml)
        self.output_dir = Path(output_dir) if output_dir else Path("./models/phase2_output")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("=" * 70)
        logger.info("  Phase 2: Nepal Vehicle Fine-tuning")
        logger.info("=" * 70)
        logger.info(f"Base model: {self.base_model}")
        logger.info(f"Dataset config: {self.dataset_yaml}")
        logger.info(f"Output dir: {self.output_dir}")
        logger.info("=" * 70)
    
    def validate_setup(self) -> bool:
        """Validate training setup"""
        logger.info("\n🔍 Validating setup...")
        
        # Check base model
        if not self.base_model.exists():
            logger.error(f"❌ Base model not found: {self.base_model}")
            logger.info("Download from Phase 1 Colab notebook")
            return False
        logger.info(f"✅ Base model found: {self.base_model}")
        
        # Check dataset config
        if not self.dataset_yaml.exists():
            logger.error(f"❌ Dataset config not found: {self.dataset_yaml}")
            logger.info("Create dataset.yaml with your Nepali vehicle images")
            return False
        
        logger.info(f"✅ Dataset config found: {self.dataset_yaml}")
        
        # Parse dataset config
        try:
            with open(self.dataset_yaml) as f:
                config = yaml.safe_load(f)
            
            logger.info(f"   Classes: {config.get('nc', '?')}")
            logger.info(f"   Train path: {config.get('train', '?')}")
            logger.info(f"   Val path: {config.get('val', '?')}")
            
            # Check if train/val paths exist
            train_path = Path(config.get('train', ''))
            val_path = Path(config.get('val', ''))
            
            if not train_path.exists():
                logger.warning(f"⚠️  Training path may not exist: {train_path}")
            if not val_path.exists():
                logger.warning(f"⚠️  Validation path may not exist: {val_path}")
                
        except Exception as e:
            logger.error(f"❌ Error parsing dataset config: {e}")
            return False
        
        logger.info("✅ Setup validation passed")
        return True
    
    def prepare_dataset_structure(self, data_dir: str = None):
        """
        Help user prepare dataset structure for training
        Expected structure:
            nepal_data/
            ├── images/
            │   ├── train/
            │   │   ├── img1.jpg
            │   │   └── img2.jpg
            │   └── val/
            │       └── img3.jpg
            └── labels/
                ├── train/
                │   ├── img1.txt
                │   └── img2.txt
                └── val/
                    └── img3.txt
        """
        logger.info("\n📊 Dataset Structure Guide")
        logger.info("=" * 70)
        logger.info("""
Expected directory structure for Nepal vehicle dataset:

nepal_data/
├── images/
│   ├── train/          # Training images (~70%)
│   │   ├── street_01.jpg
│   │   ├── street_02.jpg
│   │   └── ...
│   └── val/            # Validation images (~30%)
│       ├── street_10.jpg
│       └── ...
└── labels/             # YOLO format annotations
    ├── train/
    │   ├── street_01.txt
    │   ├── street_02.txt
    │   └── ...
    └── val/
        ├── street_10.txt
        └── ...

Each .txt file format (YOLO):
<class_id> <x_center> <y_center> <width> <height>
Each value normalized to 0-1

Example (car in center):
0 0.5 0.5 0.3 0.4

Class IDs:
0: car/SUV
1: motorcycle/scooter
2: tempo/Vikram
3: micro-bus
4: Sajha/city-bus
5: truck
6: e-rickshaw
7: bicycle/pushcart
8: person
        """)
        logger.info("=" * 70)
        
        # Helper: Create empty structure
        if data_dir:
            data_path = Path(data_dir)
            for subdir in [
                'images/train', 'images/val',
                'labels/train', 'labels/val'
            ]:
                (data_path / subdir).mkdir(parents=True, exist_ok=True)
            logger.info(f"✅ Created dataset structure at {data_path}")
    
    def train(self,
              epochs: int = 50,
              imgsz: int = 640,
              batch_size: int = 4,  # Reduced from 8 for CPU-only training (Intel Iris Xe)
              patience: int = 10,
              device: str = 'cpu',  # CPU-only for Intel i7-1255U (no dedicated GPU)
              freeze_layers: int = 10):
        """
        Fine-tune YOLOv8n on Nepal dataset
        
        Args:
            epochs: Number of training epochs
            imgsz: Input image size
            batch_size: Batch size (reduce if OOM)
            patience: Early stopping patience (epochs without improvement)
            device: GPU ID or 'cpu'
            freeze_layers: Number of backbone layers to freeze (for stability)
        """
        logger.info("\n🚀 Starting fine-tuning training...\n")
        
        try:
            # Load base model
            logger.info(f"Loading base model: {self.base_model}")
            model = YOLO(str(self.base_model))
            
            # Training configuration
            train_config = {
                'data': str(self.dataset_yaml),
                'epochs': epochs,
                'imgsz': imgsz,
                'batch': batch_size,
                'patience': patience,
                'device': device if device != 'cpu' else 'cpu',
                'project': str(self.output_dir),
                'name': f"nepal_traffic_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'save': True,
                'save_period': 5,  # Save every 5 epochs
                'cache': True,  # Cache images in RAM for speed
                'augment': True,  # Data augmentation
                'mosaic': 1.0,  # Mosaic augmentation
                'hsv_h': 0.015,  # HSV augmentation
                'hsv_s': 0.7,
                'hsv_v': 0.4,
                'degrees': 10,  # Rotation
                'translate': 0.1,  # Translation
                'scale': 0.5,  # Scale
                'flipud': 0.5,  # Vertical flip
                'fliplr': 0.5,  # Horizontal flip
                'mixup': 0.0,  # No mixup (can cause issues with Nepal data)
                'optimizer': 'SGD',  # SGD is more stable than Adam for fine-tuning
                'lr0': 0.01,  # Initial learning rate
                'lrf': 0.01,  # Final learning rate
                'momentum': 0.937,
                'weight_decay': 0.0005,
                'warmup_epochs': 3,
                'warmup_momentum': 0.8,
                'warmup_bias_lr': 0.1,
                'box': 7.5,  # Box loss weight
                'cls': 0.5,  # Class loss weight
                'dfl': 1.5,  # DFL loss weight
                'verbose': True,
                'seed': 42,
            }
            
            logger.info("Training configuration:")
            for key, value in train_config.items():
                if key not in ['data', 'project', 'name']:
                    logger.info(f"  {key}: {value}")
            
            # Run training
            logger.info("\n" + "=" * 70)
            logger.info("  Training in progress...")
            logger.info("=" * 70 + "\n")
            
            results = model.train(**train_config)
            
            logger.info("\n" + "=" * 70)
            logger.info("✅ TRAINING COMPLETED!")
            logger.info("=" * 70)
            
            # Save best model info
            best_model = Path(results.save_dir) / 'weights' / 'best.pt'
            last_model = Path(results.save_dir) / 'weights' / 'last.pt'
            
            if best_model.exists():
                logger.info(f"\n📦 Best model saved: {best_model}")
                logger.info(f"   Size: {best_model.stat().st_size / (1024**2):.2f} MB")
            
            if last_model.exists():
                logger.info(f"📦 Last model saved: {last_model}")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Training failed: {e}", exc_info=True)
            return None
    
    def validate(self, model_path: str = None, conf: float = 0.25):
        """
        Validate trained model
        
        Args:
            model_path: Path to trained model (.pt file)
            conf: Confidence threshold for validation
        """
        if model_path is None:
            # Find best model
            models = list(self.output_dir.glob('*/weights/best.pt'))
            if not models:
                logger.error("No trained models found")
                return None
            model_path = models[0]
        
        logger.info(f"\n🔍 Validating model: {model_path}")
        
        try:
            model = YOLO(str(model_path))
            results = model.val(data=str(self.dataset_yaml), conf=conf)
            
            logger.info("\nValidation Results:")
            logger.info(f"  mAP50: {results.results_dict.get('metrics/mAP50', 'N/A')}")
            logger.info(f"  mAP50-95: {results.results_dict.get('metrics/mAP50-95', 'N/A')}")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Validation failed: {e}")
            return None
    
    def export_to_openvino(self, model_path: str):
        """
        Export trained model to OpenVINO IR format
        
        Args:
            model_path: Path to trained .pt model
        """
        logger.info(f"\n🔄 Exporting to OpenVINO: {model_path}")
        
        try:
            model = YOLO(str(model_path))
            export_path = model.export(format='openvino', imgsz=640, half=False)
            
            logger.info(f"✅ OpenVINO export completed: {export_path}")
            return export_path
            
        except Exception as e:
            logger.error(f"❌ Export failed: {e}")
            return None
    
    def test_on_video(self, model_path: str, video_path: str, conf: float = 0.5):
        """
        Test trained model on video
        
        Args:
            model_path: Path to trained model
            video_path: Path to test video file
            conf: Confidence threshold
        """
        if not Path(video_path).exists():
            logger.error(f"Video not found: {video_path}")
            return None
        
        logger.info(f"\n🎬 Testing on video: {video_path}")
        logger.info(f"   Confidence threshold: {conf}")
        
        try:
            model = YOLO(str(model_path))
            
            # Run inference on video
            results = model.predict(
                source=str(video_path),
                conf=conf,
                imgsz=640,
                save=True,
                save_dir=str(self.output_dir / 'predictions'),
                verbose=False
            )
            
            logger.info(f"✅ Video inference completed")
            logger.info(f"   Output: {self.output_dir / 'predictions'}")
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Video inference failed: {e}")
            return None


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Phase 2: Fine-tune YOLOv8n on Nepal vehicle dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Full training pipeline
  python phase2_finetune_local.py -m models/yolov8n.pt -d dataset.yaml
  
  # Quick test (small dataset)
  python phase2_finetune_local.py -m models/yolov8n.pt -d dataset.yaml --epochs 3
  
  # CPU-only training
  python phase2_finetune_local.py -m models/yolov8n.pt -d dataset.yaml --device cpu
  
  # Help with dataset preparation
  python phase2_finetune_local.py --prepare-dataset ./nepal_data
        '''
    )
    
    parser.add_argument('-m', '--model', default='models/yolov8n.pt',
                       help='Path to base model from Phase 1')
    parser.add_argument('-d', '--dataset', default='dataset.yaml',
                       help='Path to dataset YAML configuration')
    parser.add_argument('-e', '--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('-b', '--batch-size', type=int, default=4,
                       help='Batch size - reduced for CPU-only training (default: 4)')
    parser.add_argument('--device', default='cpu',
                       help='Device for training: cpu or GPU ID (default: cpu)')
    parser.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience')
    parser.add_argument('--skip-validation', action='store_true',
                       help='Skip validation after training')
    parser.add_argument('--export-openvino', action='store_true',
                       help='Export trained model to OpenVINO format')
    parser.add_argument('--test-video', help='Test on video file')
    parser.add_argument('--prepare-dataset', help='Prepare dataset directory structure')
    parser.add_argument('-o', '--output', default='models/phase2_output',
                       help='Output directory for trained models')
    
    args = parser.parse_args()
    
    # Dataset preparation mode
    if args.prepare_dataset:
        logger.info("📊 Preparing dataset structure...")
        pipeline = Phase2TrainingPipeline(args.model, args.dataset, args.output)
        pipeline.prepare_dataset_structure(args.prepare_dataset)
        return 0
    
    # Training mode
    pipeline = Phase2TrainingPipeline(args.model, args.dataset, args.output)
    
    if not pipeline.validate_setup():
        return 1
    
    # Train
    results = pipeline.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=args.device,
        patience=args.patience
    )
    
    if results is None:
        return 1
    
    # Validate
    if not args.skip_validation:
        pipeline.validate()
    
    # Export to OpenVINO if requested
    if args.export_openvino:
        best_model = list(pipeline.output_dir.glob('*/weights/best.pt'))
        if best_model:
            pipeline.export_to_openvino(str(best_model[0]))
    
    # Test on video if provided
    if args.test_video:
        best_model = list(pipeline.output_dir.glob('*/weights/best.pt'))
        if best_model:
            pipeline.test_on_video(str(best_model[0]), args.test_video)
    
    logger.info("\n" + "=" * 70)
    logger.info("Phase 2 training complete!")
    logger.info("=" * 70)
    logger.info(f"\nNext steps:")
    logger.info(f"  1. Copy best model from: {pipeline.output_dir}")
    logger.info(f"  2. Update config.py to use new model")
    logger.info(f"  3. Run: python analyze.py")
    logger.info("")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
