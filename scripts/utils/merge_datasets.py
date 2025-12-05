import os
import shutil
import yaml
import random
from pathlib import Path
from tqdm import tqdm

def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def process_dataset(dataset_path, output_base, class_mapping, global_images, global_labels):
    """
    Reads a dataset and adds valid image/label pairs to the global lists.
    
    Args:
        dataset_path: Path to the root of the dataset (containing data.yaml)
        output_base: Path to the unified dataset root
        class_mapping: Function that takes (class_id, dataset_name) and returns new_class_id or None (to drop)
        global_images: List to append (src_image_path, new_image_name)
        global_labels: List to append (src_label_path, new_label_name, remapped_content)
    """
    dataset_path = Path(dataset_path)
    print(f"Processing {dataset_path.name}...")
    
    # Find all images recursively
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    images = []
    for ext in image_extensions:
        images.extend(dataset_path.rglob(f"*{ext}"))
        
    for img_path in tqdm(images, desc="Scanning"):
        # Find corresponding label
        # Assumptions: label is in a 'labels' folder parallel to 'images' or in the same folder
        # Standard YOLO: images/train/foo.jpg -> labels/train/foo.txt
        
        # Try standard replacement
        parts = list(img_path.parts)
        try:
            if 'images' in parts:
                idx = parts.index('images')
                parts[idx] = 'labels'
                label_path = Path(*parts).with_suffix('.txt')
            else:
                # If not in standard structure, look in same dir
                label_path = img_path.with_suffix('.txt')
                
            if not label_path.exists():
                # Try looking in a 'labels' sibling directory if it exists
                # e.g. root/train/foo.jpg -> root/train/labels/foo.txt is rare but possible
                # Let's stick to the most common: if not found, skip or treat as background?
                # User wants annotated data, so skip if no label found (unless we want empty background images)
                continue
                
            # Read label and remap
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            new_lines = []
            for line in lines:
                parts_line = line.strip().split()
                if not parts_line: continue
                
                cls_id = int(parts_line[0])
                new_cls_id = class_mapping(cls_id, dataset_path.name)
                
                if new_cls_id is not None:
                    # Reconstruct line with new class ID
                    new_line = f"{new_cls_id} {' '.join(parts_line[1:])}\n"
                    new_lines.append(new_line)
            
            # If we have valid labels (or if we want to keep empty images, but usually for training object detection 
            # we want positive samples primarily unless specified otherwise. Let's keep empty only if it was originally empty?
            # Actually, if we filter out the only class (e.g. the '16' class in Mixed), the image becomes empty.
            # Let's keep it if it has at least one valid object for now to ensure quality.
            if new_lines:
                # Create unique name to avoid collisions
                # prefix with dataset name
                clean_ds_name = dataset_path.name.replace(" ", "_").replace("(", "").replace(")", "")
                new_name = f"{clean_ds_name}_{img_path.name}"
                
                global_images.append((img_path, new_name))
                global_labels.append((label_path, new_name.replace(img_path.suffix, '.txt'), new_lines))
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

def main():
    # Configuration
    output_dir = Path("UNIFIED_SHEEP_DATASET")
    source_root = Path("AUTO_ANNOTATED_DATASET")
    
    if not source_root.exists():
        print(f"Error: Source {source_root} not found!")
        return

    # Prepare output directories
    if output_dir.exists():
        shutil.rmtree(output_dir)
    
    for split in ['train', 'val']:
        (output_dir / 'images' / split).mkdir(parents=True)
        (output_dir / 'labels' / split).mkdir(parents=True)

    # Collect all data
    print(f"Scanning {source_root} for annotated images...")
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    all_pairs = [] # (img_path, label_path)
    
    # Recursive scan
    for ext in image_extensions:
        for img_path in source_root.rglob(f"*{ext}"):
            # Find label
            label_path = None
            parts = list(img_path.parts)
            
            # 1. Check parallel labels folder
            if 'images' in parts:
                idx = parts.index('images')
                parts[idx] = 'labels'
                candidate = Path(*parts).with_suffix('.txt')
                if candidate.exists(): label_path = candidate
            
            # 2. Check same folder
            if not label_path:
                candidate = img_path.with_suffix('.txt')
                if candidate.exists(): label_path = candidate
            
            if label_path:
                all_pairs.append((img_path, label_path))

    print(f"Found {len(all_pairs)} valid image-label pairs.")
    
    if not all_pairs:
        print("No data found to merge!")
        return

    # Shuffle and Split
    random.shuffle(all_pairs)
    split_idx = int(len(all_pairs) * 0.8)
    train_pairs = all_pairs[:split_idx]
    val_pairs = all_pairs[split_idx:]
    
    print(f"Training: {len(train_pairs)}")
    print(f"Validation: {len(val_pairs)}")
    
    # Write to disk
    def write_split(pairs, split_name):
        print(f"Writing {split_name} split...")
        for img_path, label_path in tqdm(pairs):
            # Create unique name
            # e.g. dataset_raw_train_001.jpg
            # We use parent folder names to ensure uniqueness
            # path: AUTO_ANNOTATED_DATASET/dataset_raw/images/train/001.jpg
            # name: dataset_raw_train_001.jpg
            
            rel_path = img_path.relative_to(source_root)
            # Replace / with _
            safe_name = str(rel_path.parent).replace(os.sep, '_') + "_" + img_path.name
            
            # Copy image
            shutil.copy2(img_path, output_dir / 'images' / split_name / safe_name)
            
            # Copy label (renamed)
            label_name = Path(safe_name).with_suffix('.txt').name
            shutil.copy2(label_path, output_dir / 'labels' / split_name / label_name)

    write_split(train_pairs, 'train')
    write_split(val_pairs, 'val')
    
    # Create data.yaml
    data_yaml = {
        'path': str(output_dir.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 1,
        'names': ['sheep']
    }
    
    with open(output_dir / 'data.yaml', 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
        
    print(f"\nSuccess! Unified dataset created at {output_dir}")
    print(f"Config file: {output_dir / 'data.yaml'}")

if __name__ == "__main__":
    main()
