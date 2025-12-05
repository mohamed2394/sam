#!/usr/bin/env python3
"""
SAM3 Image Segmentation Script

This script uses Meta's SAM3 model to segment all occurrences of a text prompt in an image.
It outputs binary masks for each detected instance and optionally visualizes them.

Usage:
    python segment_image.py --image path/to/image.jpg --prompt "car" --output output_dir/
    python segment_image.py --image image.jpg --prompt "person" --visualize
"""

import argparse
import os
from pathlib import Path
import torch
from PIL import Image
import numpy as np
from transformers import Sam3Processor, Sam3Model
import matplotlib.pyplot as plt
import matplotlib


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
    
    Args:
        image_path: Path to input image
        text_prompt: Text description of objects to segment
        model: SAM3 model
        processor: SAM3 processor
        device: Device to run inference on
        threshold: Confidence threshold for detections
        mask_threshold: Threshold for mask binarization
        max_size: Maximum dimension (width or height) for the image. Larger images will be resized.
        
    Returns:
        Dictionary containing masks, boxes, and scores
    """
    # Load image
    print(f"Loading image: {image_path}")
    image = Image.open(image_path).convert("RGB")
    original_size = image.size
    
    # Resize image if it's too large to prevent OOM
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        print(f"Resizing image from {original_size} to {new_size} to fit memory constraints")
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    else:
        print(f"Image size: {image.size}")
    
    # Prepare inputs
    print(f"Segmenting objects matching: '{text_prompt}'")
    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    
    # Run inference
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Post-process results
    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs.get("original_sizes").tolist()
    )[0]
    
    num_objects = len(results['masks'])
    print(f"Found {num_objects} object(s) matching '{text_prompt}'")
    
    return {
        'masks': results['masks'],  # Binary masks resized to original image size
        'boxes': results['boxes'],  # Bounding boxes in absolute pixel coordinates (xyxy format)
        'scores': results['scores'],  # Confidence scores
        'image': image
    }


def overlay_masks(image, masks, prompt_text="objects"):
    """
    Create visualization with colored outlines around detected objects and object count.
    
    Args:
        image: PIL Image
        masks: Tensor of binary masks
        prompt_text: Text describing what objects were detected
        
    Returns:
        PIL Image with outlines and counter
    """
    from PIL import ImageDraw, ImageFont
    import cv2
    
    # Convert to numpy for OpenCV operations
    image_np = np.array(image)
    masks_np = masks.cpu().numpy().astype(np.uint8)
    n_masks = masks_np.shape[0]
    
    if n_masks == 0:
        return image
    
    # Generate distinct colors for each mask
    cmap = matplotlib.colormaps.get_cmap("rainbow").resampled(n_masks)
    colors = [
        tuple(int(c * 255) for c in cmap(i)[:3]) for i in range(n_masks)
    ]
    
    # Draw outlines for each mask
    for i, (mask, color) in enumerate(zip(masks_np, colors)):
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw contours with thick lines
        # Reverse color from RGB to BGR for OpenCV
        bgr_color = (color[2], color[1], color[0])
        cv2.drawContours(image_np, contours, -1, bgr_color, thickness=1)
    
    # Convert back to PIL
    image = Image.fromarray(image_np)
    draw = ImageDraw.Draw(image)
    
    try:
        font_size = max(30, image.size[1] // 20)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        font = ImageFont.load_default()
    
    # Add counter text at the top
    counter_text = f"Found {n_masks} {prompt_text}"
    
    # Get text bounding box for background
    bbox = draw.textbbox((0, 0), counter_text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Position at top center
    x = (image.size[0] - text_width) // 2
    y = 20
    
    # Draw background rectangle
    padding = 15
    draw.rectangle(
        [x - padding, y - padding, x + text_width + padding, y + text_height + padding],
        fill=(0, 0, 0, 200)
    )
    
    # Draw text
    draw.text((x, y), counter_text, fill=(255, 255, 255), font=font)
    
    return image


def save_results(results, output_dir, image_name, prompt_text="objects", visualize=False, save_individual_masks=False):
    """
    Save segmentation results to disk.
    
    Args:
        results: Dictionary containing masks, boxes, scores, and image
        output_dir: Directory to save results
        image_name: Base name for output files
        prompt_text: Text describing what was detected
        visualize: Whether to save visualization
        save_individual_masks: Whether to save individual mask files
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    masks = results['masks']
    boxes = results['boxes']
    scores = results['scores']
    image = results['image']
    
    # Save individual masks only if requested
    if save_individual_masks:
        for i, (mask, box, score) in enumerate(zip(masks, boxes, scores)):
            mask_array = mask.cpu().numpy().astype(np.uint8) * 255
            mask_img = Image.fromarray(mask_array)
            mask_path = output_dir / f"{image_name}_mask_{i}_score_{score:.3f}.png"
            mask_img.save(mask_path)
            print(f"Saved mask {i}: {mask_path}")
    
    # Print summary
    print(f"\nFound {len(masks)} {prompt_text}")
    for i, (box, score) in enumerate(zip(boxes, scores)):
        print(f"  Object {i+1}: Score={score:.3f}, Box={box.cpu().numpy().astype(int).tolist()}")
    
    # Save visualization if requested
    if visualize and len(masks) > 0:
        vis_image = overlay_masks(image, masks, prompt_text)
        vis_path = output_dir / f"{image_name}_visualization.png"
        vis_image.save(vis_path)
        print(f"\nSaved visualization: {vis_path}")
    
    # Save metadata
    metadata_path = output_dir / f"{image_name}_metadata.txt"
    with open(metadata_path, 'w') as f:
        f.write(f"Prompt: {prompt_text}\n")
        f.write(f"Number of objects: {len(masks)}\n\n")
        for i, (box, score) in enumerate(zip(boxes, scores)):
            f.write(f"Object {i+1}:\n")
            f.write(f"  Score: {score:.3f}\n")
            f.write(f"  Box (xyxy): {box.cpu().numpy().tolist()}\n\n")
    print(f"Saved metadata: {metadata_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Segment all occurrences of a text prompt in an image using SAM3"
    )
    parser.add_argument(
        "--image", "-i",
        type=str,
        required=True,
        help="Path to input image"
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        required=True,
        help="Text prompt describing objects to segment (e.g., 'car', 'person', 'dog')"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output",
        help="Output directory for masks and visualizations (default: output/)"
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
        help="Maximum image dimension (width or height). Larger images will be resized (default: 800)"
    )
    parser.add_argument(
        "--visualize", "-v",
        action="store_true",
        help="Save visualization with colored masks overlaid on image"
    )
    parser.add_argument(
        "--save-masks",
        action="store_true",
        help="Save individual mask files (disabled by default to save space)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on (default: cuda if available, else cpu)"
    )
    
    args = parser.parse_args()
    
    # Validate input image exists
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        return
    
    # Load model
    model, processor = load_model(args.device)
    
    # Segment image
    results = segment_image(
        args.image,
        args.prompt,
        model,
        processor,
        args.device,
        threshold=args.threshold,
        mask_threshold=args.mask_threshold,
        max_size=args.max_size
    )
    
    # Save results
    image_name = Path(args.image).stem
    save_results(
        results, 
        args.output, 
        image_name, 
        prompt_text=args.prompt,
        visualize=args.visualize,
        save_individual_masks=args.save_masks
    )
    
    print("\nSegmentation complete!")


if __name__ == "__main__":
    main()
