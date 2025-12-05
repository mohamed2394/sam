#!/usr/bin/env python3
"""
ROI-Based Sheep Counter with BoT-SORT Tracking
Counts sheep crossing a defined Region of Interest (ROI)
"""

from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import argparse
import json
from shapely.geometry import Point, Polygon


class ROICounter:
    """Counts objects crossing an ROI polygon."""
    
    def __init__(self, roi_points, count_mode='entry'):
        """
        Args:
            roi_points: List of (x, y) points defining ROI polygon
            count_mode: 'entry', 'exit', or 'both'
        """
        self.roi_polygon = Polygon(roi_points)
        self.count_mode = count_mode
        self.counted_ids = set()
        self.inside_ids = set()
        self.total_count = 0
        
    def update(self, track_id, centroid):
        """
        Update counter with new track position.
        
        Args:
            track_id: Unique track ID
            centroid: (x, y) center point of tracked object
        
        Returns:
            True if this is a new count, False otherwise
        """
        point = Point(centroid)
        is_inside = self.roi_polygon.contains(point)
        was_inside = track_id in self.inside_ids
        
        new_count = False
        
        if is_inside and not was_inside:
            # Object entered ROI
            self.inside_ids.add(track_id)
            if self.count_mode in ['entry', 'both']:
                if track_id not in self.counted_ids:
                    self.counted_ids.add(track_id)
                    self.total_count += 1
                    new_count = True
                    
        elif not is_inside and was_inside:
            # Object exited ROI
            self.inside_ids.discard(track_id)
            if self.count_mode in ['exit', 'both']:
                if track_id not in self.counted_ids:
                    self.counted_ids.add(track_id)
                    self.total_count += 1
                    new_count = True
        
        return new_count


def draw_roi(frame, roi_points, color=(0, 255, 255), thickness=3):
    """Draw ROI polygon on frame."""
    pts = np.array(roi_points, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], True, color, thickness)
    
    # Fill with semi-transparent overlay
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)


def get_centroid(box):
    """Get centroid from bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = box
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    return (cx, cy)


def count_sheep_roi(video_path: str, model_path: str, roi_config: dict, output_path: str = None):
    """
    Count sheep crossing ROI in video.
    
    Args:
        video_path: Path to input video
        model_path: Path to trained YOLO model
        roi_config: ROI configuration dict with 'points' and 'count_mode'
        output_path: Optional path to save annotated video
    """
    # Load model
    model = YOLO(model_path)
    
    # Setup ROI counter
    roi_points = roi_config['points']
    count_mode = roi_config.get('count_mode', 'entry')
    counter = ROICounter(roi_points, count_mode)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Setup video writer
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    
    print(f"Processing video: {video_path}")
    print(f"ROI mode: {count_mode}")
    print(f"Using BoT-SORT tracker with Camera Motion Compensation")
    print("-" * 60)
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Run tracking
        results = model.track(
            frame,
            persist=True,
            tracker="configs/sheep_tracker.yaml",
            conf=0.3,
            iou=0.5,
            imgsz=640,
            verbose=False
        )
        
        # Draw ROI
        draw_roi(frame, roi_points)
        
        # Process detections
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            
            for box, track_id in zip(boxes, track_ids):
                centroid = get_centroid(box)
                
                # Update counter
                new_count = counter.update(track_id, centroid)
                
                # Draw centroid
                cv2.circle(frame, centroid, 5, (0, 255, 0), -1)
                
                # Draw bounding box
                x1, y1, x2, y2 = map(int, box)
                color = (0, 255, 0) if new_count else (255, 0, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw ID
                cv2.putText(
                    frame,
                    f"ID:{track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )
        
        # Draw count overlay
        cv2.rectangle(frame, (10, 10), (350, 120), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Total Count: {counter.total_count}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )
        cv2.putText(
            frame,
            f"Currently in ROI: {len(counter.inside_ids)}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        cv2.putText(
            frame,
            f"Frame: {frame_count}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            2
        )
        
        if writer:
            writer.write(frame)
        
        # Print progress every 100 frames
        if frame_count % 100 == 0:
            print(f"Frame {frame_count}: Count = {counter.total_count}, In ROI = {len(counter.inside_ids)}")
    
    cap.release()
    if writer:
        writer.release()
    
    # Print summary
    print("\n" + "=" * 60)
    print("Counting Complete!")
    print("=" * 60)
    print(f"Total Frames: {frame_count}")
    print(f"Sheep Counted: {counter.total_count}")
    print(f"Unique IDs: {sorted(counter.counted_ids)}")
    print(f"Count Mode: {count_mode}")
    if output_path:
        print(f"Output saved: {output_path}")
    
    return counter.total_count


def create_roi_interactive(video_path: str):
    """
    Interactive ROI selection tool.
    Click to define ROI polygon, press 'c' to confirm.
    """
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("Error: Could not read video")
        return None
    
    roi_points = []
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            roi_points.append([x, y])
            cv2.circle(frame, (x, y), 5, (0, 255, 0), -1)
            if len(roi_points) > 1:
                cv2.line(frame, tuple(roi_points[-2]), tuple(roi_points[-1]), (0, 255, 255), 2)
            cv2.imshow('Define ROI', frame)
    
    cv2.namedWindow('Define ROI')
    cv2.setMouseCallback('Define ROI', mouse_callback)
    cv2.imshow('Define ROI', frame)
    
    print("Click to define ROI polygon")
    print("Press 'c' to confirm, 'r' to reset")
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and len(roi_points) >= 3:
            break
        elif key == ord('r'):
            roi_points = []
            ret, frame = cv2.VideoCapture(video_path).read()
            cv2.imshow('Define ROI', frame)
    
    cv2.destroyAllWindows()
    return roi_points


def main():
    parser = argparse.ArgumentParser(description="ROI-based sheep counting")
    parser.add_argument("video", help="Path to input video")
    parser.add_argument("--model", default="models/best.pt",
                       help="Path to trained model")
    parser.add_argument("--roi", help="Path to ROI config JSON")
    parser.add_argument("--interactive", action="store_true", help="Define ROI interactively")
    parser.add_argument("--output", help="Path to save annotated video")
    parser.add_argument("--mode", choices=['entry', 'exit', 'both'], default='entry',
                       help="Count mode: entry, exit, or both")
    
    args = parser.parse_args()
    
    # Get ROI configuration
    if args.interactive:
        roi_points = create_roi_interactive(args.video)
        if roi_points is None:
            return
        roi_config = {
            'points': roi_points,
            'count_mode': args.mode
        }
        # Save for reuse
        with open('roi_config.json', 'w') as f:
            json.dump(roi_config, f, indent=2)
        print(f"ROI config saved to roi_config.json")
        
    elif args.roi:
        with open(args.roi, 'r') as f:
            roi_config = json.load(f)
    else:
        # Default ROI (center rectangle)
        cap = cv2.VideoCapture(args.video)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        # Default: vertical line in center (gate/entrance counting)
        roi_config = {
            'points': [
                [int(width * 0.4), 0],
                [int(width * 0.6), 0],
                [int(width * 0.6), height],
                [int(width * 0.4), height]
            ],
            'count_mode': args.mode
        }
        print("Using default ROI (center vertical zone)")
    
    # Run counting
    count_sheep_roi(args.video, args.model, roi_config, args.output)


if __name__ == "__main__":
    main()
