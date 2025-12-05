#!/usr/bin/env python3
"""
SAM3 to YOLO Dataset Generator

This script processes multiple images using SAM3 and generates a YOLO-format dataset
for training object detection models. Perfect for counting applications like:
- Sheep herd counting
- Slaughtered chicken counting in slaughterhouses

Usage:
    python generate_yolo_dataset.py --images-dir images/ --prompt "sheep" --output-dir dataset/
    python generate_yolo_dataset.py --images-dir chickens/ --prompt "chicken" --output-dir chicken_dataset/
"""

import argparse
import os
from pathlib import Path
import torch
from PIL import Image
import numpy as np
from transformers import Sam3Processor, Sam3Model
from tqdm import tqdm
import yaml
import cv2


def load_model(device="cuda"):
    """Load SAM3 model and processor."""
    print(f"Loading SAM3 model on {device}...")
    model = Sam3Model.from_pretrained("facebook/sam3").to(device)
    processor = Sam3Processor.from_pretrained("facebook/sam3")
    print("Model loaded successfully!")
    return model, processor


def segment_image(image_path, text_prompt, model, processor, device, threshold=0.5, mask_threshold=0.5, max_size=800):
    """
    Segment all occurrences of the text prompt in the image.
    Returns masks and bounding boxes.
    """
    # Load image
    image = Image.open(image_path).convert("RGB")
    original_size = image.size
    
    # Resize image if it's too large to prevent OOM
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    
    # Prepare inputs
    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    
    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Post-process results
    # IMPORTANT: We must pass the ORIGINAL image size here so the processor scales boxes back up
    # The processor expects target_sizes to be (height, width)
    target_sizes = [(original_size[1], original_size[0])] # (H, W)
    
    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=target_sizes
    )[0]
    
    return {
        'masks': results['masks'],
        'boxes': results['boxes'],
        'scores': results['scores'],
        'original_size': original_size
    }


def mask_to_polygon(mask):
    """Convert binary mask to polygon coordinates."""
    mask_np = mask.cpu().numpy().astype(np.uint8)
    contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None
    
    # Get the largest contour
    contour = max(contours, key=cv2.contourArea)
    
    # Simplify contour
    epsilon = 0.001 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    
    return approx.reshape(-1, 2)


def boxes_to_yolo_format(boxes, image_width, image_height):
    """
    Convert boxes from xyxy format to YOLO format (normalized xywh).
    
    Args:
        boxes: Tensor of boxes in xyxy format
        image_width: Image width
        image_height: Image height
        
    Returns:
        List of boxes in YOLO format [x_center, y_center, width, height] (normalized)
    """
    yolo_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box.cpu().numpy()
        
        # Calculate center, width, height
        x_center = (x1 + x2) / 2
        y_center = (y1 + y2) / 2
        width = x2 - x1
        height = y2 - y1
        
        # Normalize by image dimensions
        x_center_norm = x_center / image_width
        y_center_norm = y_center / image_height
        width_norm = width / image_width
        height_norm = height / image_height
        
        # Clamp to [0, 1]
        x_center_norm = max(0, min(1, x_center_norm))
        y_center_norm = max(0, min(1, y_center_norm))
        width_norm = max(0, min(1, width_norm))
        height_norm = max(0, min(1, height_norm))
        
        yolo_boxes.append([x_center_norm, y_center_norm, width_norm, height_norm])
    
    return yolo_boxes


def save_yolo_annotation(boxes, class_id, output_path):
    """
    Save annotations in YOLO format.
    Format: class_id x_center y_center width height (all normalized)
    """
    with open(output_path, 'w') as f:
        for box in boxes:
            f.write(f"{class_id} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")


def save_mask(mask, output_path):
    """Save binary mask as PNG."""
    mask_array = mask.cpu().numpy().astype(np.uint8) * 255
    mask_img = Image.fromarray(mask_array)
    mask_img.save(output_path)


def process_dataset(images_dir, prompt, output_dir, model, processor, device, 
                   threshold=0.5, mask_threshold=0.5, max_size=800, save_masks=True):
    """
    Process all images in a directory and generate YOLO dataset.
    
    Directory structure created:
    output_dir/
        images/
            train/
            val/
        labels/
            train/
            val/
        masks/  (optional)
            train/
            val/
        data.yaml
    """
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    
    # Create directory structure
    for split in ['train', 'val']:
        (output_dir / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_dir / 'labels' / split).mkdir(parents=True, exist_ok=True)
        if save_masks:
            (output_dir / 'masks' / split).mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = []
    for ext in image_extensions:
        image_files.extend(images_dir.rglob(f"*{ext}"))
        image_files.extend(images_dir.rglob(f"*{ext.upper()}"))
    
    if not image_files:
        print(f"No images found in {images_dir}")
        return
    
    print(f"Found {len(image_files)} images to process")
    
    # Split into train/val (80/20)
    num_train = int(len(image_files) * 0.8)
    train_files = image_files[:num_train]
    val_files = image_files[num_train:]
    
    stats = {'train': {'total': 0, 'objects': 0}, 'val': {'total': 0, 'objects': 0}}
    
    # Process training images
    print("\nProcessing training images...")
    for img_path in tqdm(train_files, desc="Train"):
        process_single_image(img_path, prompt, output_dir, 'train', model, processor, 
                           device, threshold, mask_threshold, max_size, save_masks, stats)
    
    # Process validation images
    print("\nProcessing validation images...")
    for img_path in tqdm(val_files, desc="Val"):
        process_single_image(img_path, prompt, output_dir, 'val', model, processor, 
                           device, threshold, mask_threshold, max_size, save_masks, stats)
    
    # Create data.yaml
    data_yaml = {
        'path': str(output_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 1,  # number of classes
        'names': [prompt]  # class names
    }
    
    with open(output_dir / 'data.yaml', 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"\n{'='*60}")
    print(f"Dataset generation complete!")
    print(f"{'='*60}")
    print(f"Training set: {stats['train']['total']} images, {stats['train']['objects']} objects")
    print(f"Validation set: {stats['val']['total']} images, {stats['val']['objects']} objects")
    print(f"Total objects: {stats['train']['objects'] + stats['val']['objects']}")
    print(f"\nDataset saved to: {output_dir}")
    print(f"Configuration file: {output_dir / 'data.yaml'}")
    print(f"\nTo train YOLO model:")
    print(f"  yolo detect train data={output_dir / 'data.yaml'} model=yolo11n.pt epochs=100 imgsz=640")


def process_single_image(img_path, prompt, output_dir, split, model, processor, 
                         device, threshold, mask_threshold, max_size, save_masks, stats):
    """Process a single image and save annotations."""
    try:
        # Segment image
        results = segment_image(img_path, prompt, model, processor, device, 
                              threshold, mask_threshold, max_size)
        
        if len(results['masks']) == 0:
            return
        
        # Copy image to output directory
        img_output_path = output_dir / 'images' / split / img_path.name
        Image.open(img_path).save(img_output_path)
        
        # Convert boxes to YOLO format
        img_width, img_height = results['original_size']
        yolo_boxes = boxes_to_yolo_format(results['boxes'], img_width, img_height)
        
        # Save YOLO annotation
        label_path = output_dir / 'labels' / split / f"{img_path.stem}.txt"
        save_yolo_annotation(yolo_boxes, class_id=0, output_path=label_path)
        
        # Save masks if requested
        if save_masks:
            for i, mask in enumerate(results['masks']):
                mask_path = output_dir / 'masks' / split / f"{img_path.stem}_{i}.png"
                save_mask(mask, mask_path)
        
        # Update stats
        stats[split]['total'] += 1
        stats[split]['objects'] += len(results['masks'])
        
    except Exception as e:
        print(f"\nError processing {img_path.name}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate YOLO dataset from images using SAM3"
    )
    parser.add_argument(
        "--images-dir", "-i",
        type=str,
        required=True,
        help="Directory containing input images"
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        required=True,
        help="Text prompt describing objects to segment (e.g., 'sheep', 'chicken')"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        required=True,
        help="Output directory for YOLO dataset"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for detections (default: 0.5)"
    )
    parser.add_argument(
        "--mask-threshold",
        type=float,
        default=0.5,
        help="Threshold for mask binarization (default: 0.5)"
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=800,
        help="Maximum image dimension (default: 800)"
    )
    parser.add_argument(
        "--no-masks",
        action="store_true",
        help="Don't save individual mask files (saves space)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on (default: cuda if available, else cpu)"
    )
    
    args = parser.parse_args()
    
    # Validate input directory
    if not os.path.exists(args.images_dir):
        print(f"Error: Images directory not found: {args.images_dir}")
        return
    
    # Load model
    model, processor = load_model(args.device)
    
    # Process dataset
    process_dataset(
        args.images_dir,
        args.prompt,
        args.output_dir,
        model,
        processor,
        args.device,
        threshold=args.threshold,
        mask_threshold=args.mask_threshold,
        max_size=args.max_size,
        save_masks=not args.no_masks
    )


if __name__ == "__main__":
    main()
