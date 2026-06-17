# Nepal Traffic AI System - Quick Start Guide

## 60-Second Setup

### 1. Install (1 minute)

```bash
cd d:\cctv
python install.bat
```

### 2. Add Video (1 minute)

- Copy your video file to `input/` folder
- Supported: MP4, MOV (from iPhone), AVI, MKV
- If MOV, convert first: `python scripts/video_converter.py -i input/video.mov`

### 3. Run (30 seconds)

```bash
python analyze.py
```

### 4. Check Results (30 seconds)

- **Video:** `output/annotated_traffic.mp4`
- **Log:** `logs/traffic_log.csv`

---

## What You Get

✅ **Annotated Video**

- Bounding boxes around vehicles
- Vehicle class labels (car, motorcycle, bus, etc.)
- License plate text (when readable)
- Vehicle tracking IDs
- Violation warnings (red box if breaking traffic rules)
- FPS counter and timestamp

✅ **CSV Log**

```
frame, timestamp, track_id, class, confidence, x1, y1, x2, y2, plate_text, violation
1, 2026-06-09 14:22:30.123, 1, car, 0.95, 100, 200, 300, 400, KA-01-AB-1234, False
2, 2026-06-09 14:22:30.233, 1, car, 0.96, 105, 205, 305, 405, KA-01-AB-1234, False
3, 2026-06-09 14:22:30.343, 2, motorcycle, 0.88, 450, 150, 550, 250, BA-02-KH-5678, True
...
```

---

## Performance Expectations

### On Your Hardware (Intel i7-1255U, 16GB RAM)

| Configuration     | FPS       | Time for 1 Hour Video |
| ----------------- | --------- | --------------------- |
| **CPU Only**      | 3-4 fps   | ~15 hours             |
| **With OpenVINO** | 10-12 fps | ~5 hours              |

**To speed up:**

1. Convert to OpenVINO: `python scripts/convert_to_openvino.py`
2. Enable in `config.py`: `USE_OPENVINO = True`
3. Lower resolution: `TARGET_WIDTH = 640` (from 1280)

---

## Common Issues & Fixes

### 🎬 Video Problems

**Q: "Video not found" error**  
A: Check video is in `input/` folder, not subdirectories

**Q: iPhone .MOV not working**  
A: Convert to MP4 first:

```bash
python scripts/video_converter.py -i input/video.mov -o input/video.mp4
```

**Q: Very slow processing (1-2 fps)**  
A: That's normal on CPU. To speed up:

```python
# In config.py, change:
SKIP_FRAMES = 2  # Process every 3rd frame
TARGET_WIDTH = 640  # Reduce from 1280
```

### 📦 Installation Problems

**Q: "ModuleNotFoundError"**  
A: Run installer again:

```bash
python install.bat
```

**Q: OpenVINO not working**  
A: Install Intel SDK:

```bash
pip install openvino openvino-dev
python scripts/convert_to_openvino.py
```

### 📊 Accuracy Issues

**Q: License plate recognition not working**  
A:

- Plate must be clearly visible
- Set higher confidence: `OCR_CONFIDENCE_THRESHOLD = 0.7`
- Use better video quality (1080p+)

**Q: Missing vehicle detections**  
A:

- Lower confidence threshold: `CONF_THRESHOLD = 0.4` (from 0.5)
- May need fine-tuning on Nepal-specific vehicles (Phase 2)

---

## Next Steps

### For Testing

1. ✅ Run on sample videos
2. ✅ Check accuracy on your camera
3. ✅ Adjust `config.py` parameters

### For Production Deployment

1. Fine-tune on your traffic data (Phase 2)
2. Define stop zones for your camera
3. Test on 24/7 footage
4. Set up NAS storage for logs
5. Create alert system for violations

### For Government Deployment

1. Complete Phase 2 fine-tuning with Nepali data
2. Set up infrastructure (servers, storage, network)
3. Deploy across 50+ intersections
4. Integrate with control room systems
5. Train operators
6. Establish incident response protocols

---

## File Locations

| What               | Where        |
| ------------------ | ------------ |
| Input videos       | `input/`     |
| Output videos      | `output/`    |
| CSV logs           | `logs/`      |
| Models             | `models/`    |
| Training notebooks | `notebooks/` |
| Scripts            | `scripts/`   |
| Configuration      | `config.py`  |
| Main pipeline      | `analyze.py` |

---

## Useful Commands

```bash
# Test system setup
python scripts/test_system.py

# Convert video format
python scripts/video_converter.py -i input/video.mov -o input/video.mp4

# Convert model to OpenVINO
python scripts/convert_to_openvino.py

# Fine-tune on Nepal data (Phase 2)
python scripts/phase2_finetune_local.py -m models/yolov8n.pt -d dataset.yaml

# Run inference on specific video
python analyze.py

# Check logs
cat logs/traffic_log_*.csv  # Linux/Mac
type logs\traffic_log_*.csv  # Windows
```

---

## Getting Help

1. **Read README.md** — Comprehensive documentation
2. **Run test_system.py** — Diagnose issues
3. **Check troubleshooting section** — Common problems
4. **Look at example config.py** — Parameter descriptions

---

## Data Ownership

✅ **You Own:**

- All video footage processed
- All CSV logs generated
- Fine-tuned models trained on your data

❌ **Never Leaves Nepal:**

- Raw CCTV footage
- License plate database
- Live inference results

✓ **Safe to Share/Upload:**

- Model weights (.pt, .xml files)
- Training scripts
- Documentation

---

**Ready to go?**

```bash
python scripts/test_system.py  # Verify everything works
python analyze.py              # Start processing!
```

---

**Questions?** Check README.md or contact your system administrator.
