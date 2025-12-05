#!/usr/bin/env python3
"""
Unique Object Counter using YOLO Tracking

This script counts UNIQUE objects in a video by using object tracking.
Each object is assigned a unique ID and counted only once, even if it
appears in multiple frames.

Features:
- ByteTrack/BoTSORT object tracking for persistent IDs
- Counts unique objects, not per-frame detections
- Optional line crossing counter for entry/exit counting
- Detailed statistics and reporting

Usage:
    # Count unique sheep in video
    uv run count_unique.py --video sheep.mp4
    
    # Save annotated output
    uv run count_unique.py --video sheep.mp4 --output output.mp4
    
    # Use line crossing counter (objects crossing a horizontal line)
    uv run count_unique.py --video sheep.mp4 --line-position 0.5
"""

import argparse
import cv2
from ultralytics import YOLO
from pathlib import Path
import time
import json
from collections import deque, defaultdict
import numpy as np


class UniqueObjectCounter:
    """
    Counts unique objects using YOLO tracking.
    
    Uses ByteTrack to assign persistent IDs to objects across frames.
    Each unique ID is counted only once.
    """
    
    def __init__(self, model_path, conf_threshold=0.5, iou_threshold=0.5, target_class=0):
        """
        Initialize the counter.
        
        Args:
            model_path: Path to trained YOLO model (.pt file)
            conf_threshold: Confidence threshold for detections
            iou_threshold: IOU threshold for tracking
            target_class: Class ID to count (0=sheep, or None for all classes)
        """
        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.target_class = target_class  # Only count this class (0=sheep)
        
        # Tracking state
        self.unique_ids = set()  # Set of all unique track IDs seen
        self.active_tracks = {}  # Currently active tracks: {id: last_position}
        self.track_history = defaultdict(list)  # Position history per track
        
        # Line crossing counter (optional)
        self.line_position = None  # Y-coordinate of counting line (0-1 normalized)
        self.crossed_up = set()    # IDs that crossed line going up
        self.crossed_down = set()  # IDs that crossed line going down
        
        # Statistics
        self.frame_count = 0
        self.total_frames = 0
        self.fps_history = deque(maxlen=100)
        self.detections_per_frame = []
        
    def set_line_position(self, position):
        """Set the Y-coordinate for line crossing counter (0-1 normalized)."""
        self.line_position = position
        
    def process_frame(self, frame):
        """
        Process a single frame with tracking.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Annotated frame, frame detections count, unique count so far
        """
        start_time = time.time()
        h, w = frame.shape[:2]
        
        # Run YOLO tracking
        results = self.model.track(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            persist=True,
            verbose=False,
            tracker="bytetrack.yaml"  # Use ByteTrack for better tracking
        )
        
        # Get detections with track IDs
        boxes = results[0].boxes
        
        # Process each detection
        current_positions = {}
        sheep_count = 0
        
        if len(boxes) > 0 and boxes.id is not None:
            for box in boxes:
                if box.id is None:
                    continue
                
                # Filter by class - only count sheep (class 0)
                if self.target_class is not None:
                    cls_id = int(box.cls[0]) if box.cls is not None else -1
                    if cls_id != self.target_class:
                        continue
                
                sheep_count += 1
                track_id = int(box.id[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                
                # Calculate center position
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                
                # Add to unique IDs
                self.unique_ids.add(track_id)
                
                # Update position history
                self.track_history[track_id].append((center_x, center_y))
                if len(self.track_history[track_id]) > 30:
                    self.track_history[track_id].pop(0)
                
                # Store current position
                current_positions[track_id] = {
                    'bbox': (x1, y1, x2, y2),
                    'center': (center_x, center_y),
                    'confidence': conf
                }
                
                # Check line crossing
                if self.line_position is not None:
                    line_y = int(self.line_position * h)
                    history = self.track_history[track_id]
                    
                    if len(history) >= 2:
                        prev_y = history[-2][1]
                        curr_y = history[-1][1]
                        
                        # Crossed down (entering from top)
                        if prev_y < line_y <= curr_y and track_id not in self.crossed_down:
                            self.crossed_down.add(track_id)
                        # Crossed up (entering from bottom)
                        elif prev_y > line_y >= curr_y and track_id not in self.crossed_up:
                            self.crossed_up.add(track_id)
        
        # Update active tracks
        self.active_tracks = current_positions
        
        # Calculate FPS
        elapsed = time.time() - start_time
        fps = 1 / elapsed if elapsed > 0 else 0
        self.fps_history.append(fps)
        
        # Update statistics
        self.frame_count += 1
        self.detections_per_frame.append(sheep_count)  # Only count sheep
        
        # Annotate frame
        annotated_frame = self._draw_annotations(frame.copy())
        
        return annotated_frame, sheep_count, len(self.unique_ids)
    
    def _draw_annotations(self, frame):
        """Draw clean, minimal bounding boxes and statistics on frame."""
        h, w = frame.shape[:2]
        
        # Subtle green color for sheep
        sheep_color = (50, 205, 50)  # Lime green
        
        # Draw tracking boxes (clean, minimal)
        for track_id, info in self.active_tracks.items():
            x1, y1, x2, y2 = info['bbox']
            center_x, center_y = info['center']
            
            # Draw thin bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), sheep_color, 1)
            
            # Small ID label at top-left corner
            label = f"#{track_id}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(frame, (x1, y1 - label_h - 2), (x1 + label_w + 4, y1), sheep_color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Optional: Draw small center dot
            cv2.circle(frame, (center_x, center_y), 2, sheep_color, -1)
        
        # Draw counting line if set (subtle dashed appearance)
        if self.line_position is not None:
            line_y = int(self.line_position * h)
            cv2.line(frame, (0, line_y), (w, line_y), (255, 200, 0), 1)
            
            # Small line crossing counts
            line_text = f"↑{len(self.crossed_up)} ↓{len(self.crossed_down)}"
            cv2.putText(frame, line_text, (10, line_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
        
        # Draw clean statistics overlay
        self._draw_overlay(frame)
        
        return frame
    
    def _draw_overlay(self, frame):
        """Draw clean, minimal statistics overlay on frame."""
        h, w = frame.shape[:2]
        
        # Create semi-transparent overlay for top-right corner only
        overlay = frame.copy()
        
        # Compact info box in top-right corner
        box_w, box_h = 180, 70
        box_x = w - box_w - 10
        box_y = 10
        
        cv2.rectangle(overlay, (box_x, box_y), (box_x + box_w, box_y + box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw border
        cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), (50, 205, 50), 1)
        
        # Unique sheep count (main number, large)
        count_text = f"{len(self.unique_ids)}"
        (count_w, count_h), _ = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 2)
        cv2.putText(frame, count_text, (box_x + 15, box_y + 45), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (50, 205, 50), 2)
        
        # Label
        label_text = "SHEEP"
        cv2.putText(frame, label_text, (box_x + 15 + count_w + 10, box_y + 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Current in frame (small)
        current_text = f"In frame: {len(self.active_tracks)}"
        cv2.putText(frame, current_text, (box_x + 15, box_y + 62), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        
        # Bottom-left: minimal progress info (only if needed)
        if self.total_frames > 0:
            progress = (self.frame_count / self.total_frames * 100)
            # Small progress bar
            bar_w = 100
            bar_h = 4
            bar_x = 10
            bar_y = h - 15
            
            # Background
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
            # Progress
            progress_w = int(bar_w * progress / 100)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + progress_w, bar_y + bar_h), (50, 205, 50), -1)
            
            # Percentage text
            cv2.putText(frame, f"{progress:.0f}%", (bar_x + bar_w + 5, bar_y + 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    
    def get_statistics(self):
        """Get final counting statistics."""
        return {
            'unique_count': len(self.unique_ids),
            'unique_ids': list(self.unique_ids),
            'total_frames': self.frame_count,
            'avg_detections_per_frame': sum(self.detections_per_frame) / len(self.detections_per_frame) if self.detections_per_frame else 0,
            'max_detections_per_frame': max(self.detections_per_frame) if self.detections_per_frame else 0,
            'crossed_up': len(self.crossed_up),
            'crossed_down': len(self.crossed_down),
            'avg_fps': sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0
        }


def process_video(video_path, model_path, output_path=None, conf=0.5, line_position=None, display=True):
    """
    Process video file and count unique objects.
    
    Args:
        video_path: Path to input video file
        model_path: Path to YOLO model
        output_path: Optional path to save annotated video
        conf: Confidence threshold
        line_position: Optional Y-position (0-1) for line crossing counter
        display: Whether to display video during processing
    """
    video_path = Path(video_path)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        return None
    
    # Initialize counter
    counter = UniqueObjectCounter(model_path, conf_threshold=conf)
    
    if line_position is not None:
        counter.set_line_position(line_position)
        print(f"Line crossing counter enabled at Y={line_position:.1%}")
    
    # Open video
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return None
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0:
        fps = 30
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    counter.total_frames = total_frames
    
    print(f"\n{'='*60}")
    print(f"Video Information:")
    print(f"{'='*60}")
    print(f"File: {video_path.name}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps}")
    print(f"Total frames: {total_frames}")
    print(f"Duration: {total_frames/fps:.1f} seconds")
    print(f"Model: {model_path}")
    print(f"Confidence threshold: {conf}")
    print(f"{'='*60}\n")
    
    # Setup video writer if saving
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        print(f"Saving annotated video to: {output_path}")
    
    # Create window if displaying
    window_name = "Unique Object Counter"
    if display:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, min(1280, width), min(720, height))
        except cv2.error:
            print("Warning: Cannot create display window, continuing without display")
            display = False
    
    print("Processing video with tracking...")
    
    start_time = time.time()
    consecutive_failures = 0
    max_failures = 10
    
    try:
        while counter.frame_count < total_frames:
            ret, frame = cap.read()
            
            if not ret:
                consecutive_failures += 1
                if consecutive_failures < max_failures:
                    continue
                if counter.frame_count >= total_frames * 0.95:
                    print(f"\nVideo processing complete ({counter.frame_count}/{total_frames} frames)")
                else:
                    print(f"\nEnd of video ({counter.frame_count}/{total_frames} frames)")
                break
            
            consecutive_failures = 0
            
            try:
                annotated_frame, frame_detections, unique_count = counter.process_frame(frame)
            except Exception as e:
                print(f"\nError processing frame {counter.frame_count + 1}: {e}")
                continue
            
            # Save if requested
            if writer:
                writer.write(annotated_frame)
            
            # Display progress
            if counter.frame_count % 30 == 0:
                progress = (counter.frame_count / total_frames * 100)
                avg_fps = sum(counter.fps_history) / len(counter.fps_history) if counter.fps_history else 0
                print(f"Progress: {progress:.1f}% | Frame {counter.frame_count}/{total_frames} | "
                      f"Unique: {unique_count} | Current: {frame_detections} | FPS: {avg_fps:.1f}")
            
            # Display frame
            if display:
                try:
                    cv2.imshow(window_name, annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:
                        print("\nStopped by user")
                        break
                except cv2.error:
                    display = False
    
    finally:
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        
        # Get final statistics
        stats = counter.get_statistics()
        total_time = time.time() - start_time
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"Processing Complete!")
        print(f"{'='*60}")
        print(f"Total frames processed: {stats['total_frames']}")
        print(f"Processing time: {total_time:.1f} seconds")
        print(f"Average FPS: {stats['avg_fps']:.1f}")
        print(f"\n*** UNIQUE OBJECTS COUNTED: {stats['unique_count']} ***")
        print(f"\nPer-frame Statistics:")
        print(f"  Average detections/frame: {stats['avg_detections_per_frame']:.1f}")
        print(f"  Maximum detections/frame: {stats['max_detections_per_frame']}")
        
        if line_position is not None:
            print(f"\nLine Crossing Counts:")
            print(f"  Crossed UP (bottom→top): {stats['crossed_up']}")
            print(f"  Crossed DOWN (top→bottom): {stats['crossed_down']}")
        
        print(f"{'='*60}")
        
        return {
            **stats,
            'processing_time': total_time,
            'video_file': str(video_path),
            'model': model_path
        }


def save_results_json(results, output_path):
    """Save counting results to JSON file."""
    output_path = Path(output_path)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Count unique objects in video using YOLO tracking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Count unique sheep
  uv run count_unique.py --video sheep.mp4
  
  # Save annotated video
  uv run count_unique.py --video sheep.mp4 --output output.mp4
  
  # Use line crossing counter
  uv run count_unique.py --video sheep.mp4 --line-position 0.5
  
  # Save results to JSON
  uv run count_unique.py --video sheep.mp4 --json results.json
        """
    )
    
    parser.add_argument(
        "--video", "-v",
        type=str,
        required=True,
        help="Path to input video file"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="sheep_project/teacher_yolo11x/weights/best.pt",
        help="Path to YOLO model (default: teacher model)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Path to save annotated output video"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold (default: 0.5)"
    )
    parser.add_argument(
        "--line-position",
        type=float,
        default=None,
        help="Y-position (0-1) for line crossing counter (e.g., 0.5 for middle)"
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Save counting results to JSON file"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't display video (faster processing)"
    )
    
    args = parser.parse_args()
    
    # Check model exists
    if not Path(args.model).exists():
        print(f"Error: Model file not found: {args.model}")
        return 1
    
    # Process video
    results = process_video(
        video_path=args.video,
        model_path=args.model,
        output_path=args.output,
        conf=args.conf,
        line_position=args.line_position,
        display=not args.no_display
    )
    
    if results is None:
        return 1
    
    # Save JSON results if requested
    if args.json:
        save_results_json(results, args.json)
    
    return 0


if __name__ == "__main__":
    exit(main())

