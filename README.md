# Sheep Counting Platform

AI-powered sheep detection, segmentation, and counting using YOLOv11 + BoT-SORT tracking.

## 🎯 Features

- **Segmentation Model**: YOLOv11n-seg trained on 8,976 images (97% mAP)
- **ROI Counting**: Count sheep entering/exiting defined zones
- **Camera Motion Compensation**: BoT-SORT tracker handles drone footage
- **Web Tools**: ROI selector, annotation viewer

## 📁 Project Structure

```
sam/
├── configs/                 # Configuration files
│   └── sheep_tracker.yaml   # BoT-SORT tracker config
│
├── inference/               # Counting & inference scripts
│   ├── count_sheep_roi.py   # ROI-based counting
│   └── count_sheep_botsort.py
│
├── models/                  # Trained model weights
│   ├── best.pt              # YOLOv11n-seg (trained)
│   └── yolo11n-seg.pt       # Base model
│
├── scripts/                 # Training & annotation scripts
│   ├── annotation/          # SAM3 annotation pipeline
│   ├── counting/            # Counting utilities
│   ├── training/            # Training scripts
│   └── utils/               # Helper utilities
│
├── tools/web/               # Web-based tools
│   ├── roi_selector.html    # Interactive ROI editor
│   ├── review_annotations.html
│   └── live_viewer.html
│
├── test_data/               # Test videos & images
├── output/                  # Processing outputs
├── AUTO_ANNOTATED_DATASET/  # Training dataset
└── UNIFIED_SHEEP_DATASET/   # Raw dataset
```

## 🚀 Quick Start

### 1. Count Sheep with ROI

```bash
# Define ROI via web tool
python -m http.server 8000
# Open: http://localhost:8000/tools/web/roi_selector.html
# Save roi_config.json to configs/

# Run counting
uv run python inference/count_sheep_roi.py test_data/videos/sheep.mp4 \
  --roi configs/roi_config.json \
  --output output/result.mp4
```

### 2. Simple Tracking (No ROI)

```bash
uv run python inference/count_sheep_botsort.py test_data/videos/sheep.mp4 \
  --output output/tracked.mp4
```

## ⚙️ Configuration

### Tracker Config (`configs/sheep_tracker.yaml`)

Key settings for drone footage:
- `gmc_method: sparseOptFlow` - Camera motion compensation
- `with_reid: false` - Disabled (sheep look identical)
- `track_buffer: 30` - Frames to keep lost tracks

### ROI Config (`configs/roi_config.json`)

```json
{
  "points": [[x1,y1], [x2,y2], [x3,y3], [x4,y4]],
  "count_mode": "entry"  // entry, exit, or both
}
```

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| mAP@0.5 (Box) | 97.2% |
| mAP@0.5 (Mask) | 94.5% |
| Precision | 95% |
| Recall | 96% |
| Inference Speed | ~30 FPS |

## 🛠️ Development

### Re-train Model
```bash
uv run yolo segment train \
  data=AUTO_ANNOTATED_DATASET/data.yaml \
  model=models/yolo11n-seg.pt \
  epochs=100 imgsz=640
```

### Generate Annotations (SAM3)
```bash
uv run python scripts/annotation/reannotate_existing.py
```

## 📝 Requirements

- Python 3.11+
- CUDA GPU (recommended)
- Dependencies: `uv sync` or `pip install -r requirements.txt`

## 📄 License

MIT
