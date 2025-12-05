#!/usr/bin/env python3
"""
Sheep Counter with BoT-SORT Tracking
Optimized for drone footage with Camera Motion Compensation
"""

from ultralytics import YOLO
import cv2
from pathlib import Path
import argparse

def count_sheep_video(video_path: str, model_path: str, output_path: str = None):
    """
    Count unique sheep in video using BoT-SORT tracker with CMC.
    
    Args:
        video_path: Path to input video
        model_path: Path to trained YOLO segmentation model
        output_path: Optional path to save annotated video
    """
    # Load model
    model = YOLO(model_path)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Setup video writer if output requested
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Track unique IDs
    unique_ids = set()
    frame_count = 0
    
    print(f"Processing video: {video_path}")
    print(f"Using BoT-SORT tracker with Camera Motion Compensation")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Run tracking with custom config
        results = model.track(
            frame,
            persist=True,              # Maintain tracks across frames
            tracker="sheep_tracker.yaml",  # Our custom config
            conf=0.3,                  # Detection confidence
            iou=0.5,                   # NMS IoU threshold
            imgsz=640,                 # Input size
            verbose=False
        )
        
        # Extract track IDs
        if results[0].boxes.id is not None:
            track_ids = results[0].boxes.id.int().cpu().tolist()
            unique_ids.update(track_ids)
            
            # Annotate frame
            annotated_frame = results[0].plot()
            
            # Add count overlay
            cv2.putText(
                annotated_frame,
                f"Unique Sheep: {len(unique_ids)}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3
            )
            cv2.putText(
                annotated_frame,
                f"Frame: {frame_count}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )
            
            if writer:
                writer.write(annotated_frame)
            
            # Display (optional)
            cv2.imshow('Sheep Counter', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    
    print(f"\n{'='*60}")
    print(f"Counting Complete!")
    print(f"{'='*60}")
    print(f"Total Frames: {frame_count}")
    print(f"Unique Sheep Counted: {len(unique_ids)}")
    print(f"Track IDs: {sorted(unique_ids)}")
    if output_path:
        print(f"Annotated video saved: {output_path}")
    
    return len(unique_ids)


def main():
    parser = argparse.ArgumentParser(description="Count sheep in video with BoT-SORT tracking")
    parser.add_argument("video", help="Path to input video")
    parser.add_argument("--model", default="runs/segment/train/weights/best.pt", 
                       help="Path to trained model")
    parser.add_argument("--output", help="Path to save annotated video")
    
    args = parser.parse_args()
    
    count_sheep_video(args.video, args.model, args.output)


if __name__ == "__main__":
    main()
