import os
from pathlib import Path
import torch
from generate_yolo_dataset import load_model, process_dataset

def main():
    # List of directories containing raw images to annotate
    raw_dirs = [
        "dataset_raw",
        "archive",
        "archive (1)",
        "train",  # The folder named 'train' that had no labels
        "valid",  # The folder named 'valid' that had no labels
        "test"    # The folder named 'test' that had no labels
    ]
    
    output_base = Path("AUTO_ANNOTATED_DATASET")
    prompt = "sheep"
    
    # Check which directories actually exist
    valid_dirs = []
    for d in raw_dirs:
        p = Path(d)
        if p.exists() and p.is_dir():
            # Check if it has images (recursively)
            has_images = any(p.rglob("*.[jJ][pP][gG]")) or any(p.rglob("*.[pP][nN][gG]"))
            if has_images:
                valid_dirs.append(p)
            else:
                # Check subdirectories (sometimes images are in train/images)
                # But the audit showed they are likely flat or direct children
                pass
    
    if not valid_dirs:
        print("No raw directories found to process!")
        return

    print(f"Found {len(valid_dirs)} directories to annotate: {[d.name for d in valid_dirs]}")
    
    # Load model once
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        model, processor = load_model(device)
    except Exception as e:
        print(f"Error loading SAM3 model: {e}")
        return

    # Process each directory
    for source_dir in valid_dirs:
        print(f"\n{'='*50}")
        print(f"Processing directory: {source_dir}")
        print(f"{'='*50}")
        
        # We output to a subdirectory in the auto-annotated dataset to keep things organized
        # e.g. AUTO_ANNOTATED_DATASET/dataset_raw_annotated
        # But process_dataset creates train/val splits inside the output dir.
        # So we should probably treat each source dir as a separate dataset creation
        # and output to AUTO_ANNOTATED_DATASET/{source_dir_name}
        
        current_output = output_base / source_dir.name
        
        try:
            process_dataset(
                images_dir=source_dir,
                prompt=prompt,
                output_dir=current_output,
                model=model,
                processor=processor,
                device=device,
                threshold=0.4,       # Slightly lower threshold for better recall
                mask_threshold=0.5,
                max_size=1024,       # Higher res for better small object detection
                save_masks=False     # Save space, we only need boxes for YOLO usually
            )
        except Exception as e:
            print(f"Failed to process {source_dir}: {e}")

    print("\nAll annotation jobs complete.")
    print(f"Annotated datasets are in: {output_base}")

if __name__ == "__main__":
    main()
