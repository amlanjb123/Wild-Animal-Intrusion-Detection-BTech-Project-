import torch
from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple, Optional
import json

class YOLOReviewer:
    def __init__(self, model_path: str = "yolov8n.pt"):
        """
        Initialize the YOLO reviewer with a specific model.
        
        Args:
            model_path (str): Path to the YOLO model weights
        """
        self.model = YOLO(model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
    def analyze_model(self, image_path: str) -> Dict:
        """
        Analyze model performance on a single image.
        
        Args:
            image_path (str): Path to the input image
            
        Returns:
            Dict containing detection results and metrics
        """
        results = self.model(image_path)
        return self._process_results(results[0])
    
    def _process_results(self, result) -> Dict:
        """
        Process YOLO detection results into a structured format.
        
        Args:
            result: YOLO detection result object
            
        Returns:
            Dict containing processed detection information
        """
        boxes = result.boxes
        return {
            'boxes': boxes.xyxy.cpu().numpy(),
            'confidences': boxes.conf.cpu().numpy(),
            'class_ids': boxes.cls.cpu().numpy(),
            'class_names': [result.names[int(cls_id)] for cls_id in boxes.cls.cpu().numpy()]
        }
    
    def visualize_detections(self, image_path: str, save_path: Optional[str] = None):
        """
        Visualize detection results on an image.
        
        Args:
            image_path (str): Path to the input image
            save_path (Optional[str]): Path to save the visualization
        """
        results = self.model(image_path)
        result = results[0]
        
        # Create visualization
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        for box, conf, cls_id in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
            x1, y1, x2, y2 = map(int, box)
            label = f"{result.names[int(cls_id)]} {conf:.2f}"
            
            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            cv2.putText(img, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(img)
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.show()
    
    def calculate_metrics(self, predictions: Dict, ground_truth: Dict, iou_threshold: float = 0.5) -> Dict:
        """
        Calculate precision, recall, and mAP metrics.
        
        Args:
            predictions (Dict): Model predictions
            ground_truth (Dict): Ground truth annotations
            iou_threshold (float): IoU threshold for considering a detection as correct
            
        Returns:
            Dict containing precision, recall, and mAP metrics
        """
        # Implementation of metric calculation
        # This is a placeholder for the actual implementation
        return {
            'precision': 0.0,
            'recall': 0.0,
            'mAP': 0.0
        }
    
    def export_results(self, results: Dict, output_path: str):
        """
        Export detection results to a JSON file.
        Converts NumPy arrays to lists for JSON serialization.
        Args:
            results (Dict): Detection results
            output_path (str): Path to save the JSON file
        """
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            if isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            return obj
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=4, default=convert)

def main():
    # Example usage
    reviewer = YOLOReviewer()
    
    # Analyze a single image
    image_path = r"D:\New folder\Animal Recognition.v4i.yolov11\train\images\as_tr288_jpg.rf.5c679a9a5b7a7c28577da64e2fbaa922.jpg"
    results = reviewer.analyze_model(image_path)
    
    # Print detected classes and their confidence scores
    print("Detected Classes and Confidence Scores:")
    for class_name, confidence in zip(results['class_names'], results['confidences']):
        print(f"Class: {class_name}, Confidence: {confidence:.4f}")
    
    # Print the full detection results
    print("\nFull Detection Results:")
    print(json.dumps(results, indent=4, default=str))
    
    # Visualize detections
    reviewer.visualize_detections(image_path, "detection_visualization.jpg")
    
    # Export results
    reviewer.export_results(results, "detection_results.json")

if __name__ == "__main__":
    main() 