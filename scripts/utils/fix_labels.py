import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm

def get_resized_dimensions(orig_w, orig_h, max_size=1024): # Note: max_size was 1024 in batch_annotate call
    """
    Replicate the resize logic from the buggy script to find the scale factor.
    """
    if max(orig_w, orig_h) > max_size:
        ratio = max_size / max(orig_w, orig_h)
        new_w = int(orig_w * ratio)
        new_h = int(orig_h * ratio)
        return new_w, new_h
    return orig_w, orig_h

def fix_dataset_labels(dataset_dir):
    dataset_dir = Path(dataset_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    # Find all images
    images = []
    for ext in image_extensions:
        images.extend(dataset_dir.rglob(f"*{ext}"))
        images.extend(dataset_dir.rglob(f"*{ext.upper()}"))
        
    print(f"Found {len(images)} images to check in {dataset_dir}")
    
    fixed_count = 0
    
    for img_path in tqdm(images, desc="Fixing labels"):
        # Find label
        label_path = None
        parts = list(img_path.parts)
        if 'images' in parts:
            parts[parts.index('images')] = 'labels'
            label_path = Path(*parts).with_suffix('.txt')
        else:
            label_path = img_path.with_suffix('.txt')
            
        if not label_path.exists():
            continue
            
        # Get dimensions
        try:
            with Image.open(img_path) as img:
                w_orig, h_orig = img.size
                
            # Calculate what the resized dimensions were
            # The bug was: boxes were in (w_resized, h_resized) pixels
            # But we normalized by dividing by (w_orig, h_orig)
            # So value = pixel_coord / w_orig
            # Correct value should be = pixel_coord / w_resized
            # So we need to multiply by (w_orig / w_resized)
            
            w_resized, h_resized = get_resized_dimensions(w_orig, h_orig, max_size=1024)
            
            if w_resized == w_orig and h_resized == h_orig:
                continue # No resize happened, labels are likely correct (or image was small)
                
            scale_x = w_orig / w_resized
            scale_y = h_orig / h_resized
            
            # Read and fix labels
            new_lines = []
            with open(label_path, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if len(parts) < 5: continue
                
                cls = parts[0]
                x = float(parts[1]) * scale_x
                y = float(parts[2]) * scale_y
                w = float(parts[3]) * scale_x
                h = float(parts[4]) * scale_y
                
                # Clamp to 0-1 just in case
                x = max(0, min(1, x))
                y = max(0, min(1, y))
                w = max(0, min(1, w))
                h = max(0, min(1, h))
                
                new_lines.append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
            
            # Overwrite label file
            with open(label_path, 'w') as f:
                f.writelines(new_lines)
                
            fixed_count += 1
            
        except Exception as e:
            print(f"Error fixing {img_path}: {e}")
            
    print(f"Fixed labels for {fixed_count} images.")

if __name__ == "__main__":
    # Fix the auto-annotated dataset
    fix_dataset_labels("AUTO_ANNOTATED_DATASET")
