#!/usr/bin/env python3
"""
Train Student Model (YOLO11n) for Sheep Detection
Optimized for edge deployment with same augmentations as teacher.
"""

from ultralytics import YOLO
import argparse
from pathlib import Path

def train_student(
    data_yaml='UNIFIED_SHEEP_DATASET/data.yaml',
    epochs=200,
    batch=32,  # Larger batch for Nano model
    device=0,
    teacher_weights=None,  # Path to teacher weights (for reference, not used directly)
    project='sheep_project',
    name='student_yolo11n'
):
    """
    Train the Student Model (YOLO11n) with heavy augmentations.
    
    The student model uses the same augmentation strategy as the teacher
    to ensure robustness, but trains independently from scratch.
    
    Note: True knowledge distillation (using teacher predictions) would require
    custom loss implementation. This trains the student with the same data
    and augmentations as the teacher.
    """
    print("\n" + "="*60)
    print("STARTING STUDENT TRAINING (YOLO11n)")
    print("="*60)
    print(f"Data: {data_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch}")
    print(f"Device: {device}")
    if teacher_weights:
        print(f"Teacher weights (reference): {teacher_weights}")
    print("="*60 + "\n")
    
    # Load Nano model (smallest, fastest for edge deployment)
    model = YOLO('yolo11n.pt')
    
    # Training arguments matching teacher's augmentation strategy
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        project=project,
        name=name,
        patience=50,           # Early stopping patience
        save=True,
        cache=True,            # RAM caching for speed
        
        # Same heavy augmentations as teacher for robustness
        hsv_h=0.015,           # Hue variation
        hsv_s=0.7,             # Saturation (high variance for different lighting)
        hsv_v=0.4,             # Value/brightness (critical for low-light conditions)
        degrees=10.0,          # Rotation
        translate=0.1,         # Translation
        scale=0.5,             # Scale (+/- 50% for drone vs static camera)
        shear=0.0,
        perspective=0.0005,    # Minor perspective for different viewpoints
        flipud=0.0,            # No upside down sheep
        fliplr=0.5,           # Left-right flip
        mosaic=1.0,          # Always use mosaic (handles occlusions)
        mixup=0.1,            # Mixup augmentation
        copy_paste=0.1,        # Copy-paste augmentation
        
        # Optimization (same as teacher)
        optimizer='auto',
        lr0=0.01,              # Initial learning rate
        lrf=0.01,              # Final learning rate
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        box=7.5,              # Box loss gain
        cls=0.5,              # Class loss gain
        dfl=1.5,              # DFL loss gain
    )
    
    print("\n" + "="*60)
    print("STUDENT TRAINING COMPLETE")
    print("="*60)
    print(f"Best model saved at: {results.best}")
    print(f"Final metrics:")
    print(f"  - mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    print(f"  - mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
    print("="*60)
    
    return results.best

def main():
    parser = argparse.ArgumentParser(
        description='Train YOLO11n Student Model for Sheep Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic training with defaults
  uv run train_student.py
  
  # Custom epochs and batch size
  uv run train_student.py --epochs 200 --batch 32
  
  # Reference teacher weights path (for documentation)
  uv run train_student.py --teacher-weights sheep_project/teacher_yolo11x/weights/best.pt
        """
    )
    
    parser.add_argument(
        '--data',
        type=str,
        default='UNIFIED_SHEEP_DATASET/data.yaml',
        help='Path to data.yaml file (default: UNIFIED_SHEEP_DATASET/data.yaml)'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=200,
        help='Number of training epochs (default: 200)'
    )
    parser.add_argument(
        '--batch',
        type=int,
        default=32,
        help='Batch size (default: 32, adjust based on GPU memory)'
    )
    parser.add_argument(
        '--device',
        type=int,
        default=0,
        help='GPU device ID (default: 0, use -1 for CPU)'
    )
    parser.add_argument(
        '--teacher-weights',
        type=str,
        default=None,
        help='Path to teacher weights (for reference/documentation only)'
    )
    parser.add_argument(
        '--project',
        type=str,
        default='sheep_project',
        help='Project directory name (default: sheep_project)'
    )
    parser.add_argument(
        '--name',
        type=str,
        default='student_yolo11n',
        help='Run name (default: student_yolo11n)'
    )
    
    args = parser.parse_args()
    
    # Validate data file exists
    if not Path(args.data).exists():
        print(f"ERROR: Data config file not found: {args.data}")
        print("Please check the path and try again.")
        return 1
    
    # Validate teacher weights if provided
    if args.teacher_weights and not Path(args.teacher_weights).exists():
        print(f"WARNING: Teacher weights file not found: {args.teacher_weights}")
        print("Continuing without teacher weights reference...")
        args.teacher_weights = None
    
    # Run training
    try:
        best_model = train_student(
            data_yaml=args.data,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            teacher_weights=args.teacher_weights,
            project=args.project,
            name=args.name
        )
        print(f"\n✅ Training completed successfully!")
        print(f"📦 Best model: {best_model}")
        return 0
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())

