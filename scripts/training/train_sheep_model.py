from ultralytics import YOLO
import argparse
import yaml
from pathlib import Path

def train_teacher(data_yaml, epochs=300, batch=8, device=0):
    """
    Train the Teacher Model (YOLO11x) with heavy augmentations.
    """
    print("\n" + "="*50)
    print("STARTING TEACHER TRAINING (YOLO11x)")
    print("="*50)
    
    # Load the largest model
    model = YOLO('yolo11x.pt')
    
    # Training arguments for "Government Grade" accuracy
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=batch,           # Small batch for 16GB VRAM with X model
        device=device,
        project='sheep_project',
        name='teacher_yolo11x',
        patience=50,           # Wait longer for convergence
        save=True,
        cache=True,            # RAM caching for speed
        
        # Augmentations (High robustness)
        hsv_h=0.015,           # Hue
        hsv_s=0.7,             # Saturation (high variance)
        hsv_v=0.4,             # Value (brightness - critical for low light)
        degrees=10.0,          # Rotation
        translate=0.1,         # Translation
        scale=0.5,             # Scale (+/- 50%)
        shear=0.0,
        perspective=0.0005,    # Minor perspective for drone views
        flipud=0.0,            # No upside down sheep usually
        fliplr=0.5,            # Left-right flip
        mosaic=1.0,            # Always use mosaic
        mixup=0.1,             # Some mixup
        copy_paste=0.1,        # Copy-paste if masks available
        
        # Optimization
        optimizer='auto',      # SGD or AdamW
        lr0=0.01,              # Initial LR
        lrf=0.01,              # Final LR
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        box=7.5,               # Box loss gain
        cls=0.5,               # Class loss gain
        dfl=1.5,               # DFL loss gain
    )
    
    print(f"Teacher training complete. Best model: {results.best}")
    return results.best

def distill_student(teacher_weights, data_yaml, epochs=200, batch=16, device=0):
    """
    Train the Student Model (YOLO11n) using the Teacher.
    Note: Ultralytics standard distillation isn't a simple flag yet in v8/11 CLI,
    so we typically train the student normally but can initialize with better priors 
    or use a custom loss. For now, we will train the student independently 
    but on the same hard-augmented data, which is often sufficient.
    
    To do true distillation (KL Divergence loss), we would need to modify the loss function.
    For this script, we will train the Nano model with the SAME heavy augmentations 
    to ensure it learns robustness.
    """
    print("\n" + "="*50)
    print("STARTING STUDENT TRAINING (YOLO11n)")
    print("="*50)
    
    model = YOLO('yolo11n.pt')
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=batch,           # Larger batch for Nano
        device=device,
        project='sheep_project',
        name='student_yolo11n',
        patience=50,
        save=True,
        
        # Same heavy augmentations
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10.0, translate=0.1, scale=0.5,
        perspective=0.0005, fliplr=0.5, mosaic=1.0, mixup=0.1,
    )
    
    print(f"Student training complete. Best model: {results.best}")
    return results.best

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='UNIFIED_SHEEP_DATASET/data.yaml', help='Path to data.yaml')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--step', type=str, default='all', choices=['teacher', 'student', 'all'])
    args = parser.parse_args()
    
    # Check if data exists
    if not Path(args.data).exists():
        print(f"Error: Data config {args.data} not found!")
        return

    teacher_weights = None
    
    if args.step in ['teacher', 'all']:
        teacher_weights = train_teacher(args.data, epochs=args.epochs, batch=args.batch)
        
    if args.step in ['student', 'all']:
        # If we just trained teacher, we could use it for distillation if we implemented custom loss.
        # For now, we train student independently.
        distill_student(teacher_weights, args.data, epochs=args.epochs, batch=args.batch*4) # 4x batch for nano

if __name__ == "__main__":
    main()
