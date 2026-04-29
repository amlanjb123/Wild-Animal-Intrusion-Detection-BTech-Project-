import json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

def create_annotation_file(image_dir: str, output_file: str):
    """
    Create annotation file in the required format from YOLO format dataset.
    
    Args:
        image_dir: Directory containing images
        output_file: Path to save the annotation file
    """
    # Initialize YOLO model for ground truth
    model = YOLO("yolov8n.pt")
    
    # Get all image files
    image_files = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
    
    annotations = {}
    
    for img_path in image_files:
        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Could not read image {img_path}")
            continue
            
        # Get predictions (these will be our ground truth)
        results = model(img)[0]
        
        # Extract boxes and labels
        boxes = results.boxes.xyxy.cpu().numpy().tolist()
        labels = results.boxes.cls.cpu().numpy().tolist()
        
        # Store in annotations dictionary
        annotations[img_path.name] = {
            "boxes": boxes,
            "labels": labels
        }
    
    # Save annotations
    with open(output_file, 'w') as f:
        json.dump(annotations, f, indent=4)
    
    print(f"Created annotation file with {len(annotations)} images at {output_file}")

if __name__ == "__main__":
    # Update these paths according to your dataset location
    image_dir = "D:/New folder/Animal Recognition.v4i.yolov11/test/images"
    output_file = "animal_recognition_annotations.json"
    
    create_annotation_file(image_dir, output_file) 