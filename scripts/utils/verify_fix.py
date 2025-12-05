import os
from pathlib import Path
from PIL import Image
import torch
from generate_yolo_dataset import load_model, segment_image, boxes_to_yolo_format

def verify_fix():
    # Pick a random image
    dataset_dir = Path("AUTO_ANNOTATED_DATASET")
    images = list(dataset_dir.rglob("*.jpg"))
    if not images:
        print("No images found.")
        return
        
    test_img = images[0]
    print(f"Testing on {test_img}")
    
    # Load current fixed label
    label_path = None
    parts = list(test_img.parts)
    if 'images' in parts:
        parts[parts.index('images')] = 'labels'
        label_path = Path(*parts).with_suffix('.txt')
    else:
        label_path = test_img.with_suffix('.txt')
        
    if not label_path.exists():
        print("Label not found.")
        return
        
    with open(label_path, 'r') as f:
        fixed_content = f.read().strip()
    print(f"Current Fixed Label (First line): {fixed_content.splitlines()[0]}")
    
    # Run inference correctly
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(device)
    
    # Use the patched function from generate_yolo_dataset.py
    # This function now correctly passes the original size to post_process
    results = segment_image(test_img, "sheep", model, processor, device, max_size=1024)
    
    w, h = results['original_size']
    yolo_boxes = boxes_to_yolo_format(results['boxes'], w, h)
    
    if not yolo_boxes:
        print("New inference found no boxes.")
        return
        
    # Compare
    new_box = yolo_boxes[0]
    print(f"Correct Inference Label: 0 {new_box[0]:.6f} {new_box[1]:.6f} {new_box[2]:.6f} {new_box[3]:.6f}")
    
    # Calculate difference
    fixed_parts = fixed_content.splitlines()[0].split()
    f_x, f_y, f_w, f_h = map(float, fixed_parts[1:5])
    
    diff_x = abs(f_x - new_box[0])
    diff_y = abs(f_y - new_box[1])
    
    print(f"Difference: X={diff_x:.6f}, Y={diff_y:.6f}")
    
    if diff_x > 0.01 or diff_y > 0.01:
        print("MISMATCH DETECTED! The fix script was inaccurate.")
    else:
        print("MATCH! The fix script is accurate.")

if __name__ == "__main__":
    verify_fix()
