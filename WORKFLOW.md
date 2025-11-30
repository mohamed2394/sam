# YOLO Dataset Generation Workflow

## Quick Start Guide

### 1. Prepare Your Images

Organize your images into directories:

```
sheep_images/
├── sheep_001.jpg
├── sheep_002.jpg
├── sheep_003.jpg
└── ...

chicken_images/
├── chicken_001.jpg
├── chicken_002.jpg
└── ...
```

### 2. Generate YOLO Dataset

**For Sheep Counting:**
```bash
uv run generate_yolo_dataset.py \
  --images-dir sheep_images/ \
  --prompt "sheep" \
  --output-dir sheep_dataset/
```

**For Chicken Counting:**
```bash
uv run generate_yolo_dataset.py \
  --images-dir chicken_images/ \
  --prompt "chicken" \
  --output-dir chicken_dataset/
```

### 3. Review the Dataset

The script will create:
- `sheep_dataset/images/train/` - 80% of images
- `sheep_dataset/images/val/` - 20% of images  
- `sheep_dataset/labels/train/` - YOLO annotations
- `sheep_dataset/labels/val/` - YOLO annotations
- `sheep_dataset/data.yaml` - Configuration file

### 4. Train YOLO Model

```bash
# Install ultralytics
pip install ultralytics

# Train on sheep dataset
yolo detect train \
  data=sheep_dataset/data.yaml \
  model=yolo11n.pt \
  epochs=100 \
  imgsz=640 \
  batch=16

# Train on chicken dataset
yolo detect train \
  data=chicken_dataset/data.yaml \
  model=yolo11n.pt \
  epochs=100 \
  imgsz=640 \
  batch=16
```

### 5. Use Trained Model for Inference

```bash
# Count sheep in new images
yolo detect predict \
  model=runs/detect/train/weights/best.pt \
  source=new_sheep_images/ \
  save=True \
  save_txt=True

# Count chickens
yolo detect predict \
  model=runs/detect/train2/weights/best.pt \
  source=new_chicken_images/ \
  save=True \
  save_txt=True
```

## Tips for Best Results

### Image Quality
- Use high-resolution images (but they'll be resized to max 800px by default)
- Ensure good lighting and contrast
- Avoid heavily occluded objects

### Threshold Tuning
- Lower `--threshold` (e.g., 0.3) to detect more objects (may include false positives)
- Higher `--threshold` (e.g., 0.7) for more confident detections only
- Adjust `--mask-threshold` if masks are too rough or too detailed

### Memory Management
- Use `--max-size 640` for very large images or limited GPU memory
- Use `--no-masks` to save disk space (masks not needed for YOLO training)

### Dataset Size
- Aim for at least 100-200 images for good results
- More diverse images = better generalization
- Include various angles, lighting conditions, backgrounds

## Example Workflow

```bash
# 1. Test on single image first
uv run segment_image.py \
  --image test_sheep.jpg \
  --prompt "sheep" \
  --visualize

# 2. If results look good, generate full dataset
uv run generate_yolo_dataset.py \
  --images-dir all_sheep_images/ \
  --prompt "sheep" \
  --output-dir sheep_yolo_dataset/ \
  --threshold 0.4 \
  --no-masks

# 3. Train YOLO
yolo detect train \
  data=sheep_yolo_dataset/data.yaml \
  model=yolo11s.pt \
  epochs=150 \
  imgsz=640 \
  patience=50

# 4. Validate
yolo detect val \
  model=runs/detect/train/weights/best.pt \
  data=sheep_yolo_dataset/data.yaml

# 5. Deploy for counting
yolo detect predict \
  model=runs/detect/train/weights/best.pt \
  source=production_images/ \
  save=True \
  save_txt=True \
  conf=0.5
```

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce max image size
uv run generate_yolo_dataset.py ... --max-size 640

# Or use CPU (slower)
uv run generate_yolo_dataset.py ... --device cpu
```

### Too Few/Many Detections
```bash
# Adjust threshold
uv run generate_yolo_dataset.py ... --threshold 0.3  # More detections
uv run generate_yolo_dataset.py ... --threshold 0.7  # Fewer, more confident
```

### Poor YOLO Performance
- Collect more diverse training images
- Increase training epochs
- Try different YOLO model sizes (n, s, m, l, x)
- Augment your dataset with YOLO's built-in augmentation
