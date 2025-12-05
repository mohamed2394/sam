from pathlib import Path
import torch
from tqdm import tqdm
from generate_yolo_dataset import load_model, segment_image
import shutil
import cv2
import numpy as np
from PIL import Image

def mask_to_polygon(mask: torch.Tensor, image_width: int, image_height: int):
    """
    Convert binary mask to normalized polygon coordinates.
    Returns flattened list: [x1, y1, x2, y2, ...]
    """
    mask_np = mask.cpu().numpy().astype(np.uint8)
    contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None
    
    # Get the largest contour
    contour = max(contours, key=cv2.contourArea)
    
    # Simplify contour to reduce polygon complexity
    epsilon = 0.002 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    
    # Flatten and normalize coordinates
    polygon = []
    for point in approx.reshape(-1, 2):
        x_norm = point[0] / image_width
        y_norm = point[1] / image_height
        # Clamp to [0, 1]
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))
        polygon.extend([x_norm, y_norm])
    
    return polygon

def save_visualization(img_path: Path, masks, output_dir: Path):
    """Save visualization with colored masks."""
    image = cv2.imread(str(img_path))
    if image is None:
        return
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    overlay = image.copy()
    
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 0), (0, 128, 0), (0, 0, 128)
    ]
    
    for i, mask in enumerate(masks):
        color = colors[i % len(colors)]
        mask_np = mask.cpu().numpy().astype(np.uint8)
        
        if mask_np.shape != image.shape[:2]:
            mask_np = cv2.resize(mask_np, (image.shape[1], image.shape[0]))
        
        colored_mask = np.zeros_like(image)
        colored_mask[mask_np > 0] = color
        overlay = cv2.addWeighted(overlay, 1.0, colored_mask, 0.4, 0)
        
        contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, 2)
    
    # Add count
    cv2.putText(overlay, f"Detections: {len(masks)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{img_path.stem}.png"
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), overlay_bgr)

def main():
    dataset_root = Path("AUTO_ANNOTATED_DATASET")
    if not dataset_root.exists():
        print("Dataset root not found!")
        return

    # Create visualization output directory
    viz_dir = Path("annotation_visualizations")
    viz_dir.mkdir(exist_ok=True)

    # FULL DATASET PROCESSING
    print(f"Scanning for images in {dataset_root}...")
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    all_images = []
    for ext in image_extensions:
        all_images.extend(dataset_root.rglob(f"*{ext}"))
        all_images.extend(dataset_root.rglob(f"*{ext.upper()}"))
        
    print(f"Found {len(all_images)} images.")
    
    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading SAM3 model on {device}...")
    try:
        model, processor = load_model(device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Process ALL images
    print(f"Processing all {len(all_images)} images with SAM3 polygon segmentation...")
    print(f"Visualizations will be saved to: {viz_dir}")
    
    success_count = 0
    error_count = 0
    
    for img_path in tqdm(all_images):
        try:
            # Determine label path
            label_path = None
            parts = list(img_path.parts)
            if 'images' in parts:
                parts[parts.index('images')] = 'labels'
                label_path = Path(*parts).with_suffix('.txt')
                label_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                label_path = img_path.with_suffix('.txt')
            
            # Run inference
            results = segment_image(img_path, "sheep", model, processor, device, max_size=1024)
            
            # Convert masks to polygons
            w, h = results['original_size']
            polygons = []
            for mask in results['masks']:
                polygon = mask_to_polygon(mask, w, h)
                if polygon and len(polygon) >= 6:
                    polygons.append(polygon)
            
            # Write label file with polygon format
            with open(label_path, 'w') as f:
                for polygon in polygons:
                    coords_str = ' '.join(f"{coord:.6f}" for coord in polygon)
                    f.write(f"0 {coords_str}\n")
            
            # Save visualization every 10 images
            if success_count % 10 == 0:
                save_visualization(img_path, results['masks'], viz_dir)
            
            success_count += 1
            
        except Exception as e:
            error_count += 1
            
    print(f"\nRe-annotation complete.")
    print(f"Successfully processed: {success_count}")
    print(f"Errors: {error_count}")
    print(f"Visualizations saved to: {viz_dir}")

if __name__ == "__main__":
    main()
