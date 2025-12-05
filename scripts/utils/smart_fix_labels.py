import os
from pathlib import Path
import torch
import numpy as np
from generate_yolo_dataset import load_model, segment_image, boxes_to_yolo_format
from tqdm import tqdm
import random

def calculate_transform_matrix(bad_boxes, good_boxes):
    """
    Find the linear transformation y = mx + c that maps bad_boxes to good_boxes.
    We assume the error is consistent (scaling + shift).
    """
    if len(bad_boxes) == 0 or len(good_boxes) == 0:
        return None
        
    # We need to match boxes. Simple heuristic: closest centers.
    pairs = []
    for b_bad in bad_boxes:
        bx, by, bw, bh = b_bad
        
        best_dist = float('inf')
        best_good = None
        
        for b_good in good_boxes:
            gx, gy, gw, gh = b_good
            dist = (bx - gx)**2 + (by - gy)**2
            if dist < 0.05: # Threshold for matching
                if dist < best_dist:
                    best_dist = dist
                    best_good = b_good
        
        if best_good:
            pairs.append((b_bad, best_good))
            
    if len(pairs) < 3:
        return None
        
    # Calculate scales
    # We want: good_x = scale_x * bad_x + shift_x
    # But since we normalized, it's likely just a scale factor difference due to padding.
    
    # Let's try to find median ratios
    ratios_x = []
    ratios_y = []
    ratios_w = []
    ratios_h = []
    
    for bad, good in pairs:
        # Avoid division by zero
        if bad[0] > 0.01: ratios_x.append(good[0] / bad[0])
        if bad[1] > 0.01: ratios_y.append(good[1] / bad[1])
        if bad[2] > 0.01: ratios_w.append(good[2] / bad[2])
        if bad[3] > 0.01: ratios_h.append(good[3] / bad[3])
        
    return {
        'scale_x': np.median(ratios_x) if ratios_x else 1.0,
        'scale_y': np.median(ratios_y) if ratios_y else 1.0,
        'scale_w': np.median(ratios_w) if ratios_w else 1.0,
        'scale_h': np.median(ratios_h) if ratios_h else 1.0
    }

def smart_fix_dataset():
    dataset_dir = Path("AUTO_ANNOTATED_DATASET")
    images = list(dataset_dir.rglob("*.jpg"))
    
    if not images:
        print("No images found.")
        return

    print("Loading model for calibration...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(device)
    
    # Pick 10 random images to calibrate
    samples = random.sample(images, min(10, len(images)))
    transforms = []
    
    print("Calibrating transformation parameters...")
    for img_path in samples:
        # Get bad label
        label_path = None
        parts = list(img_path.parts)
        if 'images' in parts:
            parts[parts.index('images')] = 'labels'
            label_path = Path(*parts).with_suffix('.txt')
        else:
            label_path = img_path.with_suffix('.txt')
            
        if not label_path.exists(): continue
        
        with open(label_path, 'r') as f:
            lines = f.readlines()
            bad_boxes = []
            for line in lines:
                parts = list(map(float, line.strip().split()[1:]))
                bad_boxes.append(parts)
                
        # Get good label (Inference)
        # Note: We must use the patched segment_image which uses original size
        results = segment_image(img_path, "sheep", model, processor, device, max_size=1024)
        w, h = results['original_size']
        good_boxes = boxes_to_yolo_format(results['boxes'], w, h)
        
        t = calculate_transform_matrix(bad_boxes, good_boxes)
        if t:
            transforms.append(t)
            print(f"Sample {img_path.name}: {t}")
            
    if not transforms:
        print("Could not calibrate. Re-run annotation might be necessary.")
        return
        
    # Average the transforms
    avg_scale_x = np.mean([t['scale_x'] for t in transforms])
    avg_scale_y = np.mean([t['scale_y'] for t in transforms])
    avg_scale_w = np.mean([t['scale_w'] for t in transforms])
    avg_scale_h = np.mean([t['scale_h'] for t in transforms])
    
    print(f"\nFinal Calibration:")
    print(f"Scale X: {avg_scale_x:.4f}")
    print(f"Scale Y: {avg_scale_y:.4f}")
    print(f"Scale W: {avg_scale_w:.4f}")
    print(f"Scale H: {avg_scale_h:.4f}")
    
    # Apply to all files
    print("\nApplying fix to all label files...")
    all_labels = list(dataset_dir.rglob("*.txt"))
    
    for label_path in tqdm(all_labels):
        if label_path.name == "classes.txt": continue
        
        with open(label_path, 'r') as f:
            lines = f.readlines()
            
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5: continue
            
            cls = parts[0]
            x = float(parts[1]) * avg_scale_x
            y = float(parts[2]) * avg_scale_y
            w = float(parts[3]) * avg_scale_w
            h = float(parts[4]) * avg_scale_h
            
            # Clamp
            x = max(0, min(1, x))
            y = max(0, min(1, y))
            w = max(0, min(1, w))
            h = max(0, min(1, h))
            
            new_lines.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
            
        with open(label_path, 'w') as f:
            f.writelines(new_lines)
            
    print("Done! Labels fixed.")

if __name__ == "__main__":
    smart_fix_dataset()
