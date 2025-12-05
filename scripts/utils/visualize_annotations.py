import streamlit as st
import random
import os
from pathlib import Path
from PIL import Image, ImageDraw
import glob

def load_yolo_label(label_path, img_width, img_height):
    """Parse YOLO label file and return list of boxes [x, y, w, h, class_id]"""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
        
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # Convert to pixel coordinates
                x = (x_center - width/2) * img_width
                y = (y_center - height/2) * img_height
                w = width * img_width
                h = height * img_height
                
                boxes.append((x, y, w, h, class_id))
    return boxes

def draw_boxes(image, boxes):
    """Draw bounding boxes on the image"""
    draw = ImageDraw.Draw(image)
    for x, y, w, h, class_id in boxes:
        draw.rectangle([x, y, x+w, y+h], outline="red", width=3)
        # Optional: Draw label background
        draw.text((x, y-10), f"Sheep", fill="red")
    return image

def main():
    st.set_page_config(layout="wide", page_title="Sheep Dataset Visualizer")
    st.title("🐑 Auto-Annotated Dataset Viewer")
    
    dataset_root = Path("AUTO_ANNOTATED_DATASET")
    
    if not dataset_root.exists():
        st.error(f"Directory {dataset_root} not found!")
        return

    # Sidebar controls
    st.sidebar.header("Controls")
    
    # Filter Toggle
    show_only_annotated = st.sidebar.checkbox("Show only annotated images", value=True)
    
    # Pagination
    page_size = st.sidebar.number_input("Images per page", min_value=10, max_value=100, value=20, step=10)
    
    # Filter logic
    # We need to separate scanning from filtering
    # Let's restructure:
    # 1. Scan ALL images (cached)
    # 2. Apply Filter (computed)
    # 3. Paginate (computed)
    
    if 'scanned_images' not in st.session_state:
        st.info("Scanning for images...")
        image_extensions = {'*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp'}
        all_images = []
        for ext in image_extensions:
            all_images.extend(dataset_root.rglob(ext))
            all_images.extend(dataset_root.rglob(ext.upper()))
        st.session_state.scanned_images = [str(p) for p in all_images]
        st.success(f"Scanned {len(st.session_state.scanned_images)} total images.")

    # Apply Filter
    filtered_images = []
    if show_only_annotated:
        # This can be slow if we check file existence every time. 
        # Let's cache the annotation status? Or just check fast.
        # For 9000 images, checking exists() might take a few seconds.
        # Let's do it smart: check only when displaying? No, we need total count for pagination.
        # We'll iterate.
        
        # Optimization: Cache annotated list
        if 'annotated_images' not in st.session_state:
             st.session_state.annotated_images = []
             progress_bar = st.sidebar.progress(0)
             for i, p in enumerate(st.session_state.scanned_images):
                img_path = Path(p)
                # Check label
                label_path = None
                parts = list(img_path.parts)
                if 'images' in parts:
                    parts[parts.index('images')] = 'labels'
                    candidate = Path(*parts).with_suffix('.txt')
                    if candidate.exists(): label_path = candidate
                
                if not label_path:
                    candidate = img_path.with_suffix('.txt')
                    if candidate.exists(): label_path = candidate
                
                if label_path:
                    st.session_state.annotated_images.append(p)
                
                if i % 100 == 0:
                    progress_bar.progress(i / len(st.session_state.scanned_images))
             progress_bar.empty()
        
        filtered_images = st.session_state.annotated_images
    else:
        filtered_images = st.session_state.scanned_images

    total_images = len(filtered_images)
    st.sidebar.markdown(f"**Total Images:** {total_images}")

    if total_images == 0:
        st.warning("No images found matching criteria.")
        return

    # Pagination Logic
    if 'page_number' not in st.session_state:
        st.session_state.page_number = 0

    total_pages = max(1, (total_images + page_size - 1) // page_size)
    
    # Ensure page number is valid
    if st.session_state.page_number >= total_pages:
        st.session_state.page_number = total_pages - 1
    
    col_prev, col_page, col_next = st.columns([1, 2, 1])
    with col_prev:
        if st.button("Previous"):
            st.session_state.page_number = max(0, st.session_state.page_number - 1)
    
    with col_next:
        if st.button("Next"):
            st.session_state.page_number = min(total_pages - 1, st.session_state.page_number + 1)
            
    with col_page:
        st.markdown(f"**Page {st.session_state.page_number + 1} / {total_pages}**")

    # Slice
    start_idx = st.session_state.page_number * page_size
    end_idx = start_idx + page_size
    current_batch = filtered_images[start_idx:end_idx]

    # Display grid
    cols = st.columns(4)
    for idx, img_path_str in enumerate(current_batch):
        img_path = Path(img_path_str)
        
        # Find label (logic repeated but fast enough for 20 images)
        label_path = None
        parts = list(img_path.parts)
        if 'images' in parts:
            parts[parts.index('images')] = 'labels'
            candidate = Path(*parts).with_suffix('.txt')
            if candidate.exists(): label_path = candidate
        if not label_path:
            candidate = img_path.with_suffix('.txt')
            if candidate.exists(): label_path = candidate
                
        # Load and draw
        try:
            img = Image.open(img_path).convert("RGB")
            if label_path:
                boxes = load_yolo_label(label_path, img.width, img.height)
                img = draw_boxes(img, boxes)
                caption = f"{img_path.name}\n({len(boxes)} sheep)"
            else:
                caption = f"{img_path.name}\n(No Label)"
            
            with cols[idx % 4]:
                st.image(img, caption=caption, use_container_width=True)
                
        except Exception as e:
            st.error(f"Error loading {img_path.name}: {e}")

if __name__ == "__main__":
    main()
