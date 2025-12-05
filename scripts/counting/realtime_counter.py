#!/usr/bin/env python3
"""
Real-time Object Counting with YOLO

This script uses a trained YOLO model to count objects in real-time from:
- Webcam feed
- Video files
- RTSP streams (IP cameras)

Perfect for:
- Sheep herd counting in real-time
- Chicken counting on slaughterhouse production lines
- Any real-time counting application

Usage:
    # Webcam
    python realtime_counter.py --model sheep_model.pt --source 0
    
    # Video file
    python realtime_counter.py --model chicken_model.pt --source video.mp4
    
    # IP camera
    python realtime_counter.py --model model.pt --source rtsp://192.168.1.100:554/stream
"""

import argparse
import cv2
from ultralytics import YOLO
from collections import deque
import time
import numpy as np


class ObjectCounter:
    """Real-time object counter with tracking and statistics."""
    
    def __init__(self, model_path, conf_threshold=0.5, show_boxes=True, show_trails=False):
        """
        Initialize the counter.
        
        Args:
            model_path: Path to trained YOLO model
            conf_threshold: Confidence threshold for detections
            show_boxes: Whether to draw bounding boxes
            show_trails: Whether to show object trails
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.show_boxes = show_boxes
        self.show_trails = show_trails
        
        # Statistics
        self.frame_count = 0
        self.fps_history = deque(maxlen=30)
        self.count_history = deque(maxlen=100)
        
        # Tracking trails
        self.trails = {}  # {track_id: deque of positions}
        self.max_trail_length = 30
        
    def process_frame(self, frame):
        """
        Process a single frame and return annotated frame with count.
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Annotated frame, current count
        """
        start_time = time.time()
        
        # Run YOLO tracking
        results = self.model.track(
            frame,
            conf=self.conf_threshold,
            persist=True,
            verbose=False
        )
        
        # Get detections
        boxes = results[0].boxes
        current_count = len(boxes)
        
        # Annotate frame
        annotated_frame = frame.copy()
        
        if len(boxes) > 0:
            # Draw boxes and trails
            for box in boxes:
                if self.show_boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    
                    # Draw bounding box
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Draw confidence
                    label = f"{conf:.2f}"
                    cv2.putText(
                        annotated_frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                    )
                
                # Track trails
                if self.show_trails and box.id is not None:
                    track_id = int(box.id[0])
                    center_x = int((box.xyxy[0][0] + box.xyxy[0][2]) / 2)
                    center_y = int((box.xyxy[0][1] + box.xyxy[0][3]) / 2)
                    
                    if track_id not in self.trails:
                        self.trails[track_id] = deque(maxlen=self.max_trail_length)
                    
                    self.trails[track_id].append((center_x, center_y))
                    
                    # Draw trail
                    points = list(self.trails[track_id])
                    for i in range(1, len(points)):
                        thickness = int(np.sqrt(self.max_trail_length / float(i + 1)) * 2)
                        cv2.line(annotated_frame, points[i-1], points[i], (0, 255, 255), thickness)
        
        # Calculate FPS
        elapsed = time.time() - start_time
        fps = 1 / elapsed if elapsed > 0 else 0
        self.fps_history.append(fps)
        avg_fps = sum(self.fps_history) / len(self.fps_history)
        
        # Update statistics
        self.frame_count += 1
        self.count_history.append(current_count)
        
        # Draw statistics overlay
        self._draw_overlay(annotated_frame, current_count, avg_fps)
        
        return annotated_frame, current_count
    
    def _draw_overlay(self, frame, count, fps):
        """Draw statistics overlay on frame."""
        h, w = frame.shape[:2]
        
        # Create semi-transparent overlay
        overlay = frame.copy()
        
        # Top bar with count
        cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Count text (large)
        count_text = f"COUNT: {count}"
        font_scale = 2.0
        thickness = 3
        (text_w, text_h), _ = cv2.getTextSize(count_text, cv2.FONT_HERSHEY_BOLD, font_scale, thickness)
        text_x = (w - text_w) // 2
        text_y = 60
        
        # Draw text with shadow
        cv2.putText(frame, count_text, (text_x + 2, text_y + 2), 
                   cv2.FONT_HERSHEY_BOLD, font_scale, (0, 0, 0), thickness + 2)
        cv2.putText(frame, count_text, (text_x, text_y), 
                   cv2.FONT_HERSHEY_BOLD, font_scale, (0, 255, 0), thickness)
        
        # Bottom bar with stats
        stats_y = h - 60
        cv2.rectangle(overlay, (0, stats_y), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # FPS
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (20, h - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Frame count
        frame_text = f"Frame: {self.frame_count}"
        cv2.putText(frame, frame_text, (20, h - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Average count
        if len(self.count_history) > 0:
            avg_count = sum(self.count_history) / len(self.count_history)
            avg_text = f"Avg: {avg_count:.1f}"
            (avg_w, _), _ = cv2.getTextSize(avg_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            cv2.putText(frame, avg_text, (w - avg_w - 20, h - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Max count
        if len(self.count_history) > 0:
            max_count = max(self.count_history)
            max_text = f"Max: {max_count}"
            (max_w, _), _ = cv2.getTextSize(max_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.putText(frame, max_text, (w - max_w - 20, h - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)


def main():
    parser = argparse.ArgumentParser(
        description="Real-time object counting with YOLO"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        help="Path to trained YOLO model (.pt file)"
    )
    parser.add_argument(
        "--source", "-s",
        type=str,
        default="0",
        help="Video source: webcam index (0), video file path, or RTSP URL"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confidence threshold (default: 0.5)"
    )
    parser.add_argument(
        "--no-boxes",
        action="store_true",
        help="Don't show bounding boxes"
    )
    parser.add_argument(
        "--trails",
        action="store_true",
        help="Show object movement trails"
    )
    parser.add_argument(
        "--save",
        type=str,
        help="Save output video to file"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Resize frame width (maintains aspect ratio)"
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="Display in fullscreen mode"
    )
    
    args = parser.parse_args()
    
    # Initialize counter
    counter = ObjectCounter(
        args.model,
        conf_threshold=args.conf,
        show_boxes=not args.no_boxes,
        show_trails=args.trails
    )
    
    # Open video source
    source = args.source
    if source.isdigit():
        source = int(source)
    
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source: {source}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0:
        fps = 30
    
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Calculate display size
    if args.width:
        display_width = args.width
        display_height = int(original_height * (args.width / original_width))
    else:
        display_width = original_width
        display_height = original_height
    
    print(f"Video source: {source}")
    print(f"Resolution: {original_width}x{original_height}")
    print(f"Display size: {display_width}x{display_height}")
    print(f"FPS: {fps}")
    print(f"\nControls:")
    print(f"  'q' or ESC - Quit")
    print(f"  'f' - Toggle fullscreen")
    print(f"  SPACE - Pause/Resume")
    print(f"\nStarting counter...\n")
    
    # Setup video writer if saving
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.save, fourcc, fps, (display_width, display_height))
        print(f"Saving output to: {args.save}")
    
    # Create window
    window_name = "Real-time Object Counter"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    if args.fullscreen:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    paused = False
    fullscreen = args.fullscreen
    
    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                
                if not ret:
                    print("End of video or error reading frame")
                    break
                
                # Process frame
                annotated_frame, count = counter.process_frame(frame)
                
                # Resize for display
                if display_width != original_width:
                    annotated_frame = cv2.resize(annotated_frame, (display_width, display_height))
                
                # Save if requested
                if writer:
                    writer.write(annotated_frame)
            
            # Display
            cv2.imshow(window_name, annotated_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # 'q' or ESC
                break
            elif key == ord('f'):  # Toggle fullscreen
                fullscreen = not fullscreen
                if fullscreen:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                else:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            elif key == ord(' '):  # Pause/Resume
                paused = not paused
                print("PAUSED" if paused else "RESUMED")
    
    finally:
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        # Print final statistics
        print(f"\n{'='*60}")
        print(f"Session Statistics:")
        print(f"{'='*60}")
        print(f"Total frames processed: {counter.frame_count}")
        if len(counter.count_history) > 0:
            print(f"Average count: {sum(counter.count_history) / len(counter.count_history):.1f}")
            print(f"Maximum count: {max(counter.count_history)}")
            print(f"Minimum count: {min(counter.count_history)}")
        if len(counter.fps_history) > 0:
            print(f"Average FPS: {sum(counter.fps_history) / len(counter.fps_history):.1f}")


if __name__ == "__main__":
    main()
