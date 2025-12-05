import shutil
from pathlib import Path
import os

def cleanup():
    # Directories that are safe to remove AFTER a successful merge
    # These are the raw sources or intermediate datasets
    targets = [
        "dataset_raw",
        "archive",
        "archive (1)",
        "Mixed-1",
        "Sheep segmnetation.v4i.yolov8",
        "Sheep.v4i.yolov8",
        "sheep.v1i.yolov8",
        "sheep.v2-sheep1.yolov8",
        "Video Dataset of Sheep Activity (Grazing, Running, Sitting)",
        # "AUTO_ANNOTATED_DATASET" # Keep this for a bit until we are sure
    ]
    
    print("The following directories are slated for deletion:")
    for t in targets:
        p = Path(t)
        if p.exists():
            size_bytes = sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
            size_mb = size_bytes / (1024 * 1024)
            print(f" - {t} ({size_mb:.2f} MB)")
        else:
            print(f" - {t} (Not found)")
            
    confirm = input("\nAre you sure you want to delete these directories? This cannot be undone. (yes/no): ")
    
    if confirm.lower() == 'yes':
        for t in targets:
            p = Path(t)
            if p.exists():
                print(f"Deleting {t}...")
                try:
                    shutil.rmtree(t)
                except Exception as e:
                    print(f"Error deleting {t}: {e}")
        print("\nCleanup complete.")
    else:
        print("\nCleanup cancelled.")

if __name__ == "__main__":
    cleanup()
