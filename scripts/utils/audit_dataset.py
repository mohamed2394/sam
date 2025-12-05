import os
from pathlib import Path
import yaml
import glob

def analyze_directory(path):
    path = Path(path)
    if not path.exists():
        return None
        
    stats = {
        'images': 0,
        'labels': 0,
        'yaml': [],
        'subdirs': [],
        'structure': 'unknown'
    }
    
    # Image extensions
    img_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    # Walk through directory
    for root, dirs, files in os.walk(path):
        root_path = Path(root)
        
        # Check for images and labels
        for f in files:
            ext = Path(f).suffix.lower()
            if ext in img_exts:
                stats['images'] += 1
            elif ext == '.txt':
                stats['labels'] += 1
            elif ext in {'.yaml', '.yml'}:
                stats['yaml'].append(str(root_path / f))
                
        # Check structure hints
        if 'images' in dirs and 'labels' in dirs:
            stats['structure'] = 'yolo_standard'
        elif 'train' in dirs and 'val' in dirs:
            stats['structure'] = 'split_root'
            
    return stats

def main():
    # Directories to check based on user request
    target_patterns = [
        "archive", "archive (1)", "dataset_raw", 
        "test", "train", "valid", 
        "Video Dataset*", "output", 
        "Mixed-1", "sheep*", "Sheep*"
    ]
    
    # Expand patterns
    base_dir = Path('.')
    targets = set()
    for pattern in target_patterns:
        for p in base_dir.glob(pattern):
            if p.is_dir():
                targets.add(p)
    
    print(f"Found {len(targets)} directories to analyze.\n")
    
    for target in sorted(targets):
        print(f"--- Analyzing: {target} ---")
        stats = analyze_directory(target)
        
        print(f"  Structure Type: {stats['structure']}")
        print(f"  Images: {stats['images']}")
        print(f"  Labels (.txt): {stats['labels']}")
        if stats['yaml']:
            print(f"  Config files: {len(stats['yaml'])}")
            for y in stats['yaml']:
                print(f"    - {y}")
        
        # Sample a label file if exists to verify format
        if stats['labels'] > 0:
            try:
                # Find first txt file
                found = False
                for root, _, files in os.walk(target):
                    for f in files:
                        if f.endswith('.txt') and 'classes' not in f:
                            with open(os.path.join(root, f), 'r') as txt:
                                content = txt.read().strip().split('\n')[0]
                                print(f"  Sample Annotation ({f}): {content}")
                                found = True
                                break
                    if found: break
            except Exception as e:
                print(f"  Could not read sample label: {e}")
        print("")

if __name__ == "__main__":
    main()
