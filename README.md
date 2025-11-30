# SAM3 Image Segmentation

This project uses Meta's SAM3 model to segment objects in images and generate YOLO training datasets.

## Use Cases

- **Sheep herd counting** - Count sheep in pasture images
- **Slaughtered chicken counting** - Count chickens in slaughterhouse processing lines
- **Any object counting task** - Generate training data for custom YOLO models

## Setup

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Accept SAM3 model terms:**
   - Visit https://huggingface.co/facebook/sam3
   - Click "Agree and access repository"
   - You need to share your contact information to access the model

3. **Login to Hugging Face (if needed):**
   ```bash
   huggingface-cli login
   ```

## Usage

### Single Image Segmentation

Segment objects in a single image:

```bash
# Basic usage with visualization
uv run segment_image.py --image photo.jpg --prompt "sheep" --visualize

# Save individual masks
uv run segment_image.py --image photo.jpg --prompt "chicken" --visualize --save-masks

# Custom thresholds and max size
uv run segment_image.py --image photo.jpg --prompt "sheep" --threshold 0.3 --max-size 640 --visualize
```

### Generate YOLO Dataset (Batch Processing)

Process multiple images and create a YOLO-format dataset for training:

```bash
# Sheep counting dataset
uv run generate_yolo_dataset.py --images-dir sheep_images/ --prompt "sheep" --output-dir sheep_dataset/

# Chicken counting dataset
uv run generate_yolo_dataset.py --images-dir chicken_images/ --prompt "chicken" --output-dir chicken_dataset/

# Without saving masks (saves space)
uv run generate_yolo_dataset.py --images-dir images/ --prompt "sheep" --output-dir dataset/ --no-masks
```

The script will:
- Process all images in the input directory
- Split into 80% train / 20% validation
- Generate YOLO-format annotations (bounding boxes)
- Optionally save segmentation masks
- Create `data.yaml` configuration file

### Train YOLO Model

After generating the dataset, train a YOLO model:

```bash
# Install ultralytics
pip install ultralytics

# Train YOLO model
yolo detect train data=sheep_dataset/data.yaml model=yolo11n.pt epochs=100 imgsz=640
```

## Command-Line Arguments

### segment_image.py

- `--image, -i`: Path to input image (required)
- `--prompt, -p`: Text description of objects to segment (required)
- `--output, -o`: Output directory (default: `output/`)
- `--threshold`: Confidence threshold (default: 0.5)
- `--mask-threshold`: Mask binarization threshold (default: 0.5)
- `--max-size`: Maximum image dimension (default: 800)
- `--visualize, -v`: Save visualization with colored outlines
- `--save-masks`: Save individual mask files
- `--device`: Device to use - `cuda` or `cpu`

### generate_yolo_dataset.py

- `--images-dir, -i`: Directory containing input images (required)
- `--prompt, -p`: Text description of objects (required)
- `--output-dir, -o`: Output directory for dataset (required)
- `--threshold`: Confidence threshold (default: 0.5)
- `--mask-threshold`: Mask binarization threshold (default: 0.5)
- `--max-size`: Maximum image dimension (default: 800)
- `--no-masks`: Don't save individual mask files
- `--device`: Device to use - `cuda` or `cpu`

## Output Structure

### Single Image
```
output/
├── image_name_visualization.png  # Visualization with outlines and counter
└── image_name_metadata.txt       # Bounding boxes and scores
```

### YOLO Dataset
```
dataset/
├── images/
│   ├── train/          # 80% of images
│   └── val/            # 20% of images
├── labels/
│   ├── train/          # YOLO format annotations
│   └── val/
├── masks/              # Optional segmentation masks
│   ├── train/
│   └── val/
└── data.yaml           # YOLO configuration
```

## Notes

- First run will download the SAM3 model (~3.4GB)
- GPU with 16GB VRAM recommended
- Images are automatically resized to fit memory
- Supports JPG, PNG, BMP, TIFF, WEBP formats
- YOLO format: `class_id x_center y_center width height` (normalized)
