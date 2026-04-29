import torch
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from transformers import DetrImageProcessor, DetrForObjectDetection
from typing import List, Dict, Tuple
import torch.nn.functional as F
from pathlib import Path
import json

class HybridDetector:
    def __init__(self, yolo_model_path: str = "yolov8n.pt", detr_model_name: str = "facebook/detr-resnet-50"):
        # Initialize YOLOv8
        self.yolo_model = YOLO(yolo_model_path)
        
        # Initialize DETR
        self.detr_processor = DetrImageProcessor.from_pretrained(detr_model_name)
        self.detr_model = DetrForObjectDetection.from_pretrained(detr_model_name)
        
        # Move DETR to GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.detr_model.to(self.device)
        self.detr_model.eval()
        
        # Confidence thresholds
        self.yolo_conf_threshold = 0.25
        self.detr_conf_threshold = 0.7
        self.iou_threshold = 0.5
        
    def compute_iou(self, box1: List[float], box2: List[float]) -> float:
        """Compute IoU between two bounding boxes."""
        x1, y1, x2, y2 = box1
        x1g, y1g, x2g, y2g = box2
        
        xi1, yi1 = max(x1, x1g), max(y1, y1g)
        xi2, yi2 = min(x2, x2g), min(y2, y2g)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (x2g - x1g) * (y2g - y1g)
        union = box1_area + box2_area - inter_area
        
        return inter_area / union if union > 0 else 0

    def weighted_box_fusion(self, yolo_boxes: List[List[float]], yolo_scores: List[float],
                          detr_boxes: List[List[float]], detr_scores: List[float]) -> Tuple[List[List[float]], List[float]]:
        """Fuse boxes using weighted box fusion algorithm."""
        # Ensure all inputs are lists
        yolo_boxes = list(yolo_boxes)
        yolo_scores = list(yolo_scores)
        detr_boxes = list(detr_boxes)
        detr_scores = list(detr_scores)
        
        if not yolo_boxes and not detr_boxes:
            return [], []
        elif not yolo_boxes:
            return detr_boxes, detr_scores
        elif not detr_boxes:
            return yolo_boxes, yolo_scores
        
        all_boxes = yolo_boxes + detr_boxes
        all_scores = yolo_scores + detr_scores
        
        # Normalize scores
        all_scores = F.softmax(torch.tensor(all_scores), dim=0).tolist()
        
        # Group boxes by IoU
        groups = []
        used = set()
        
        for i, box1 in enumerate(all_boxes):
            if i in used:
                continue
                
            current_group = [i]
            used.add(i)
            
            for j, box2 in enumerate(all_boxes):
                if j in used:
                    continue
                    
                if self.compute_iou(box1, box2) > self.iou_threshold:
                    current_group.append(j)
                    used.add(j)
            
            groups.append(current_group)
        
        # Fuse boxes in each group
        fused_boxes = []
        fused_scores = []
        
        for group in groups:
            if len(group) == 1:
                idx = group[0]
                fused_boxes.append(all_boxes[idx])
                fused_scores.append(all_scores[idx])
            else:
                # Weighted average of boxes
                weights = [all_scores[idx] for idx in group]
                boxes = [all_boxes[idx] for idx in group]
                
                weighted_box = np.average(boxes, weights=weights, axis=0)
                weighted_score = np.average([all_scores[idx] for idx in group])
                
                fused_boxes.append(weighted_box.tolist())
                fused_scores.append(weighted_score)
        
        return fused_boxes, fused_scores

    def detect(self, image_input):
        """Perform hybrid detection on an image.
        
        Args:
            image_input: Can be either a path to an image file or a numpy array (BGR format)
        """
        # Handle both image path and numpy array input
        if isinstance(image_input, str):
            # If input is a file path
            image_bgr = cv2.imread(image_input)
            if image_bgr is None:
                raise ValueError(f"Could not read image from path: {image_input}")
        else:
            # If input is already a numpy array
            image_bgr = image_input
            
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        
        # YOLOv8 detection
        yolo_results = self.yolo_model(image_bgr)[0]
        yolo_boxes = yolo_results.boxes.xyxy.cpu().numpy().tolist()
        yolo_scores = yolo_results.boxes.conf.cpu().numpy().tolist()
        yolo_classes = yolo_results.boxes.cls.cpu().numpy().tolist()
        
        # Filter YOLO detections by confidence
        valid_yolo = [(box, score, cls) for box, score, cls in zip(yolo_boxes, yolo_scores, yolo_classes)
                     if score > self.yolo_conf_threshold]
        
        if valid_yolo:
            yolo_boxes, yolo_scores, yolo_classes = zip(*valid_yolo)
            yolo_boxes = list(yolo_boxes)
            yolo_scores = list(yolo_scores)
            yolo_classes = list(yolo_classes)
        else:
            yolo_boxes, yolo_scores, yolo_classes = [], [], []
        
        # DETR detection
        inputs = self.detr_processor(images=pil_image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.detr_model(**inputs)
        
        target_sizes = torch.tensor([pil_image.size[::-1]])
        detr_results = self.detr_processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=self.detr_conf_threshold
        )[0]
        
        detr_boxes = detr_results["boxes"].cpu().numpy().tolist()
        detr_scores = detr_results["scores"].cpu().numpy().tolist()
        detr_labels = detr_results["labels"].cpu().numpy().tolist()
        
        # Fuse detections
        fused_boxes, fused_scores = self.weighted_box_fusion(
            yolo_boxes, yolo_scores, detr_boxes, detr_scores
        )
        
        # Prepare final results
        results = {
            "boxes": fused_boxes,
            "scores": fused_scores,
            "yolo_detections": {
                "boxes": yolo_boxes,
                "scores": yolo_scores,
                "classes": yolo_classes
            },
            "detr_detections": {
                "boxes": detr_boxes,
                "scores": detr_scores,
                "labels": detr_labels
            }
        }
        
        return results

    def visualize(self, image_path: str, results: Dict, output_path: str = None):
        """Visualize detection results."""
        image = cv2.imread(image_path)
        
        # Draw fused detections
        for box, score in zip(results["boxes"], results["scores"]):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, f"Score: {score:.2f}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if output_path:
            cv2.imwrite(output_path, image)
        
        cv2.imshow("Hybrid Detection Results", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def calculate_metrics(self, predictions: List[List[float]], ground_truth: List[List[float]], 
                         iou_threshold: float = 0.5) -> Dict[str, float]:
        """
        Calculate precision and recall for a set of predictions against ground truth.
        
        Args:
            predictions: List of predicted bounding boxes [x1, y1, x2, y2]
            ground_truth: List of ground truth bounding boxes [x1, y1, x2, y2]
            iou_threshold: IoU threshold for considering a detection as correct
            
        Returns:
            Dictionary containing precision, recall, and F1 score
        """
        if not predictions or not ground_truth:
            return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}
        
        # Calculate IoU matrix
        iou_matrix = np.zeros((len(predictions), len(ground_truth)))
        for i, pred in enumerate(predictions):
            for j, gt in enumerate(ground_truth):
                iou_matrix[i, j] = self.compute_iou(pred, gt)
        
        # Find best matches
        matched_preds = set()
        matched_gts = set()
        true_positives = 0
        
        # Match predictions to ground truth
        for i in range(len(predictions)):
            best_iou = 0
            best_gt = -1
            
            for j in range(len(ground_truth)):
                if j not in matched_gts and iou_matrix[i, j] > best_iou:
                    best_iou = iou_matrix[i, j]
                    best_gt = j
            
            if best_iou >= iou_threshold:
                true_positives += 1
                matched_preds.add(i)
                matched_gts.add(best_gt)
        
        # Calculate metrics
        precision = true_positives / len(predictions) if predictions else 0
        recall = true_positives / len(ground_truth) if ground_truth else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "true_positives": true_positives,
            "false_positives": len(predictions) - true_positives,
            "false_negatives": len(ground_truth) - true_positives
        }

    def evaluate_on_dataset(self, image_dir: str, annotation_file: str) -> Dict[str, Dict[str, float]]:
        """
        Evaluate the hybrid detector on a dataset with ground truth annotations.
        
        Args:
            image_dir: Directory containing images
            annotation_file: Path to JSON file containing ground truth annotations
                            Format: {"image_name.jpg": {"boxes": [[x1,y1,x2,y2],...], "labels": [...]}}
        
        Returns:
            Dictionary containing metrics for YOLO, DETR, and hybrid detections
        """
        # Load annotations
        with open(annotation_file, 'r') as f:
            annotations = json.load(f)
        
        # Initialize metrics accumulators
        yolo_metrics = {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}
        detr_metrics = {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}
        hybrid_metrics = {"precision": 0.0, "recall": 0.0, "f1_score": 0.0}
        
        num_images = len(annotations)
        
        # Process each image
        for image_name, gt_data in annotations.items():
            image_path = str(Path(image_dir) / image_name)
            if not Path(image_path).exists():
                print(f"Warning: Image {image_path} not found")
                continue
            
            # Get predictions
            results = self.detect(image_path)
            
            # Calculate metrics for each model
            yolo_metrics_img = self.calculate_metrics(
                results["yolo_detections"]["boxes"],
                gt_data["boxes"]
            )
            
            detr_metrics_img = self.calculate_metrics(
                results["detr_detections"]["boxes"],
                gt_data["boxes"]
            )
            
            hybrid_metrics_img = self.calculate_metrics(
                results["boxes"],
                gt_data["boxes"]
            )
            
            # Accumulate metrics
            for metric in ["precision", "recall", "f1_score"]:
                yolo_metrics[metric] += yolo_metrics_img[metric]
                detr_metrics[metric] += detr_metrics_img[metric]
                hybrid_metrics[metric] += hybrid_metrics_img[metric]
        
        # Average metrics
        for metric in ["precision", "recall", "f1_score"]:
            yolo_metrics[metric] /= num_images
            detr_metrics[metric] /= num_images
            hybrid_metrics[metric] /= num_images
        
        return {
            "yolo": yolo_metrics,
            "detr": detr_metrics,
            "hybrid": hybrid_metrics
        }

def main():
    # Initialize hybrid detector
    detector = HybridDetector()
    
    # Example usage for single image
    image_path = r"D:\New folder\Animal Recognition.v4i.yolov11\train\images\af_tr12_jpg.rf.91a327a75f605050ca8a8505d0718c0b.jpg"
    results = detector.detect(image_path)
    
    # Visualize results
    detector.visualize(image_path, results, "hybrid_detection_result.jpg")
    
    # Print detection statistics
    print(f"Number of YOLO detections: {len(results['yolo_detections']['boxes'])}")
    print(f"Number of DETR detections: {len(results['detr_detections']['boxes'])}")
    print(f"Number of fused detections: {len(results['boxes'])}")
    
    # Example usage for dataset evaluation
    # image_dir = "path/to/images"
    # annotation_file = "path/to/annotations.json"
    # metrics = detector.evaluate_on_dataset(image_dir, annotation_file)
    # print("\nEvaluation Metrics:")
    # print("YOLO:", metrics["yolo"])
    # print("DETR:", metrics["detr"])
    # print("Hybrid:", metrics["hybrid"])

if __name__ == "__main__":
    main() 