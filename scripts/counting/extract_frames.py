import cv2
import os
import argparse
from pathlib import Path
from tqdm import tqdm

def extract_frames_from_video(video_path, output_dir, interval_frames=30):
    """
    Extract frames from a video file.
    
    Args:
        video_path: Path to the video file.
        output_dir: Directory to save extracted frames.
        interval_frames: Save every Nth frame.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return

    video_name = video_path.stem
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % interval_frames == 0:
            output_filename = f"{video_name}_frame_{frame_count:06d}.jpg"
            output_path = output_dir / output_filename
            cv2.imwrite(str(output_path), frame)
            saved_count += 1
            
        frame_count += 1
        
    cap.release()
    return saved_count

def process_video_directory(source_dir, output_dir, interval=30):
    """
    Recursively find videos in source_dir and extract frames to output_dir.
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    video_extensions = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
    
    # Find all video files recursively
    video_files = []
    for ext in video_extensions:
        video_files.extend(source_path.rglob(f"*{ext}"))
        video_files.extend(source_path.rglob(f"*{ext.upper()}"))
        
    print(f"Found {len(video_files)} videos in {source_dir}")
    
    total_frames = 0
    for video_file in tqdm(video_files, desc="Processing videos"):
        # Create a subfolder structure in output or just flat? 
        # User wants a unified dataset, so flat might be easier for the next step, 
        # but filenames must be unique. We used video_name prefix so it should be fine.
        
        frames_extracted = extract_frames_from_video(video_file, output_path, interval)
        if frames_extracted:
            total_frames += frames_extracted
            
    print(f"Extraction complete. {total_frames} frames saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Extract frames from videos for dataset creation")
    parser.add_argument("--source", "-s", required=True, help="Source directory containing videos")
    parser.add_argument("--output", "-o", required=True, help="Output directory for extracted frames")
    parser.add_argument("--interval", "-i", type=int, default=30, help="Extract every Nth frame (default: 30)")
    
    args = parser.parse_args()
    
    process_video_directory(args.source, args.output, args.interval)

if __name__ == "__main__":
    main()
