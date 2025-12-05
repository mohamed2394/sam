#!/usr/bin/env python3
"""
Video Sheep Counter using YOLO11x Teacher Model

This script processes video files and counts sheep using the trained teacher model.
Perfect for batch processing videos and generating counting reports.

Usage:
    # Count sheep in a video file
    uv run count_video.py --video sheep_pasture.mp4
    
    # Save annotated output
    uv run count_video.py --video input.mp4 --output output.mp4
    
    # Custom confidence threshold
    uv run count_video.py --video input.mp4 --conf 0.6
"""

import argparse
import cv2
from ultralytics import YOLO
from pathlib import Path
import time
import json
from collections import deque
import numpy as np


class VideoSheepCounter:
    """Video-based sheep counter using YOLO teacher model."""
    
    def __init__(self, model_path, conf_threshold=0.5):
        """
        Initialize the counter.
        
        Args:
            model_path: Path to trained YOLO model (.pt file)
            conf_threshold: Confidence threshold for detections
        """
        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # Statistics
        self.frame_count = 0
        self.total_frames = 0
        self.fps_history = deque(maxlen=100)
        self.count_history = deque()
        self.frame_times = []
        
    def process_frame(self, frame):
        """
        Process a single frame and return annotated frame with count.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Annotated frame, current count, detections list
        """
        start_time = time.time()
        
        # Run YOLO detection
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            verbose=False
        )
        
        # Get detections
        boxes = results[0].boxes
        current_count = len(boxes)
        
        # Store detections info
        detections = []
        if len(boxes) > 0:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf
                })
        
        # Annotate frame
        annotated_frame = frame.copy()
        
        # Draw bounding boxes
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            # Draw bounding box (green for sheep)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw confidence score
            label = f"{conf:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated_frame, (x1, y1 - label_h - 4), (x1 + label_w, y1), (0, 255, 0), -1)
            cv2.putText(
                annotated_frame, label, (x1, y1 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
            )
        
        # Calculate FPS
        elapsed = time.time() - start_time
        fps = 1 / elapsed if elapsed > 0 else 0
        self.fps_history.append(fps)
        self.frame_times.append(elapsed)
        
        # Update statistics
        self.frame_count += 1
        self.count_history.append(current_count)
        
        # Draw statistics overlay
        self._draw_overlay(annotated_frame, current_count, fps)
        
        return annotated_frame, current_count, detections
    
    def _draw_overlay(self, frame, count, fps):
        """Draw statistics overlay on frame."""
        h, w = frame.shape[:2]
        
        # Create semi-transparent overlay
        overlay = frame.copy()
        
        # Top bar with count
        cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Count text (large, prominent)
        count_text = f"SHEEP COUNT: {count}"
        font_scale = 2.5
        thickness = 4
        (text_w, text_h), baseline = cv2.getTextSize(
            count_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        text_x = (w - text_w) // 2
        text_y = 70
        
        # Draw text with shadow for visibility
        cv2.putText(frame, count_text, (text_x + 3, text_y + 3), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 2)
        cv2.putText(frame, count_text, (text_x, text_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
        
        # Model info
        model_text = "YOLO11x Teacher Model"
        cv2.putText(frame, model_text, (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Bottom bar with stats
        stats_y = h - 80
        cv2.rectangle(overlay, (0, stats_y), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # FPS
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (20, h - 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Frame count and progress
        progress = (self.frame_count / self.total_frames * 100) if self.total_frames > 0 else 0
        frame_text = f"Frame: {self.frame_count}/{self.total_frames} ({progress:.1f}%)"
        cv2.putText(frame, frame_text, (20, h - 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Average count
        if len(self.count_history) > 0:
            avg_count = sum(self.count_history) / len(self.count_history)
            avg_text = f"Avg Count: {avg_count:.1f}"
            (avg_w, _), _ = cv2.getTextSize(avg_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.putText(frame, avg_text, (w - avg_w - 20, h - 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Max count
        if len(self.count_history) > 0:
            max_count = max(self.count_history)
            max_text = f"Max: {max_count}"
            (max_w, _), _ = cv2.getTextSize(max_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.putText(frame, max_text, (w - max_w - 20, h - 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)


def process_video(video_path, model_path, output_path=None, conf=0.5, display=True):
    """
    Process video file and count sheep.
    
    Args:
        video_path: Path to input video file
        model_path: Path to YOLO model
        output_path: Optional path to save annotated video
        conf: Confidence threshold
        display: Whether to display video during processing
    """
    video_path = Path(video_path)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        return None
    
    # Initialize counter
    counter = VideoSheepCounter(model_path, conf_threshold=conf)
    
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
    window_name = "Sheep Counter - YOLO11x Teacher Model"
    if display:
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, min(1280, width), min(720, height))
        except cv2.error as e:
            print(f"Warning: Cannot create display window ({e})")
            print("Continuing without display (use --no-display flag to suppress this warning)")
            display = False
    
    # Store all results for summary
    all_results = []
    start_time = time.time()
    
    print("Processing video...")
    if display:
        print("Press 'q' to quit, SPACE to pause/resume\n")
    
    paused = False
    frames_read = 0
    
    try:
        consecutive_failures = 0
        max_consecutive_failures = 10
        
        # Process all frames
        while True:
            if paused:
                if display:
                    key = cv2.waitKey(30) & 0xFF
                    if key == ord(' '):
                        paused = False
                continue
                
            ret, frame = cap.read()
            frames_read += 1
            
            if not ret:
                consecutive_failures += 1
                # Try to continue reading - sometimes OpenCV fails temporarily
                if consecutive_failures < max_consecutive_failures:
                    continue
                # Check if we've processed enough frames
                if counter.frame_count >= total_frames * 0.95:  # 95% is close enough
                    print(f"\nVideo processing complete (processed {counter.frame_count}/{total_frames} frames)")
                else:
                    print(f"\nEnd of video reached early (read {frames_read} frames, processed {counter.frame_count}/{total_frames})")
                break
            
            consecutive_failures = 0  # Reset on successful read
            
            try:
                # Process frame
                annotated_frame, count, detections = counter.process_frame(frame)
            except Exception as e:
                print(f"\nError processing frame {counter.frame_count + 1}: {e}")
                import traceback
                traceback.print_exc()
                # Don't break on processing errors, continue to next frame
                continue
            
            # Store results
            all_results.append({
                'frame': counter.frame_count,
                'count': count,
                'detections': detections,
                'timestamp': counter.frame_count / fps
            })
            
            # Save if requested
            if writer:
                writer.write(annotated_frame)
            
            # Display progress every 30 frames
            if counter.frame_count % 30 == 0:
                    progress = (counter.frame_count / total_frames * 100)
                    avg_fps = sum(counter.fps_history) / len(counter.fps_history) if counter.fps_history else 0
                    print(f"Progress: {progress:.1f}% | Frame {counter.frame_count}/{total_frames} | "
                          f"Current: {count} | Avg: {sum(counter.count_history[-30:])/min(30, len(counter.count_history)):.1f} | "
                          f"FPS: {avg_fps:.1f}")
                    # Debug: Check if we should continue
                    if counter.frame_count >= total_frames:
                        print(f"Reached total frames: {counter.frame_count} >= {total_frames}")
                
                # Display frame
                if display:
                    try:
                        cv2.imshow(window_name, annotated_frame)
                        
                        # Handle keyboard input
                        key = cv2.waitKey(1) & 0xFF
                        
                        if key == ord('q') or key == 27:  # 'q' or ESC
                            print("\nStopped by user")
                            break
                        elif key == ord(' '):  # Pause/Resume
                            paused = not paused
                            print("PAUSED" if paused else "RESUMED")
                    except cv2.error:
                        # Display not available, continue without it
                        display = False
    
    finally:
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        if display:
            cv2.destroyAllWindows()
        
        # Calculate final statistics
        total_time = time.time() - start_time
        avg_fps = sum(counter.fps_history) / len(counter.fps_history) if counter.fps_history else 0
        avg_count = sum(counter.count_history) / len(counter.count_history) if counter.count_history else 0
        max_count = max(counter.count_history) if counter.count_history else 0
        min_count = min(counter.count_history) if counter.count_history else 0
        
        # Print summary
        print(f"\n{'='*60}")
        print(f"Processing Complete!")
        print(f"{'='*60}")
        print(f"Total frames processed: {counter.frame_count}")
        print(f"Processing time: {total_time:.1f} seconds")
        print(f"Average FPS: {avg_fps:.1f}")
        print(f"\nCounting Statistics:")
        print(f"  Average count: {avg_count:.1f}")
        print(f"  Maximum count: {max_count}")
        print(f"  Minimum count: {min_count}")
        print(f"  Total detections: {sum(counter.count_history)}")
        print(f"{'='*60}")
        
        return {
            'total_frames': counter.frame_count,
            'avg_count': avg_count,
            'max_count': max_count,
            'min_count': min_count,
            'total_detections': sum(counter.count_history),
            'processing_time': total_time,
            'avg_fps': avg_fps,
            'results': all_results
        }


def save_results_json(results, output_path):
    """Save counting results to JSON file."""
    output_path = Path(output_path)
    
    # Prepare summary
    summary = {
        'video_info': {
            'total_frames': results['total_frames'],
            'processing_time_seconds': results['processing_time'],
            'avg_fps': results['avg_fps']
        },
        'counting_stats': {
            'average_count': results['avg_count'],
            'maximum_count': results['max_count'],
            'minimum_count': results['min_count'],
            'total_detections': results['total_detections']
        },
        'per_frame_results': results['results']
    }
    
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Count sheep in video using YOLO11x Teacher Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic counting with display
  uv run count_video.py --video sheep_pasture.mp4
  
  # Save annotated video
  uv run count_video.py --video input.mp4 --output output.mp4
  
  # Save results to JSON
  uv run count_video.py --video input.mp4 --json results.json
  
  # Custom confidence threshold
  uv run count_video.py --video input.mp4 --conf 0.6
  
  # No display (faster processing)
  uv run count_video.py --video input.mp4 --no-display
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

