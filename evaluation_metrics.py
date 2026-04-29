import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score
from typing import List, Dict, Tuple
import json
from pathlib import Path
from hybrid_detection import HybridDetector

class DetectionMetrics:
    def __init__(self, iou_threshold: float = 0.5):
        self.iou_threshold = iou_threshold
        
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

    def calculate_map(self, predictions: List[List[float]], ground_truth: List[List[float]], 
                     scores: List[float], iou_threshold: float = 0.5) -> float:
        """
        Calculate mean Average Precision (mAP) for object detection.
        """
        if not predictions or not ground_truth:
            return 0.0

        # Sort predictions by confidence score
        sorted_indices = np.argsort(scores)[::-1]
        predictions = [predictions[i] for i in sorted_indices]
        scores = [scores[i] for i in sorted_indices]

        # Initialize variables
        tp = np.zeros(len(predictions))
        fp = np.zeros(len(predictions))
        gt_matched = set()

        # Match predictions to ground truth
        for i, pred in enumerate(predictions):
            best_iou = 0
            best_gt_idx = -1

            for j, gt in enumerate(ground_truth):
                if j not in gt_matched:
                    iou = self.compute_iou(pred, gt)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j

            if best_iou >= iou_threshold:
                tp[i] = 1
                gt_matched.add(best_gt_idx)
            else:
                fp[i] = 1

        # Calculate precision and recall
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        precision = tp_cumsum / (tp_cumsum + fp_cumsum)
        recall = tp_cumsum / len(ground_truth)

        # Calculate AP using 11-point interpolation
        ap = 0
        for t in np.arange(0, 1.1, 0.1):
            if np.sum(recall >= t) == 0:
                p = 0
            else:
                p = np.max(precision[recall >= t])
            ap += p / 11.0

        return ap

    def generate_confusion_matrix(self, predictions: List[List[float]], 
                                ground_truth: List[List[float]], 
                                scores: List[float]) -> np.ndarray:
        """
        Generate confusion matrix for object detection.
        """
        if not predictions or not ground_truth:
            return np.zeros((2, 2))

        # Initialize confusion matrix
        cm = np.zeros((2, 2))  # [TP, FP], [FN, TN]

        # Match predictions to ground truth
        gt_matched = set()
        for pred, score in zip(predictions, scores):
            best_iou = 0
            best_gt_idx = -1

            for j, gt in enumerate(ground_truth):
                if j not in gt_matched:
                    iou = self.compute_iou(pred, gt)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j

            if best_iou >= self.iou_threshold:
                cm[0, 0] += 1  # True Positive
                gt_matched.add(best_gt_idx)
            else:
                cm[0, 1] += 1  # False Positive

        # False Negatives are unmatched ground truth boxes
        cm[1, 0] = len(ground_truth) - len(gt_matched)

        return cm

    def plot_confusion_matrix(self, cm: np.ndarray, save_path: str = None):
        """
        Plot confusion matrix using seaborn.
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='g', cmap='Blues',
                   xticklabels=['Predicted Positive', 'Predicted Negative'],
                   yticklabels=['Actual Positive', 'Actual Negative'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path)
        plt.close()

    def plot_precision_recall_curve(self, predictions: List[List[float]], 
                                  ground_truth: List[List[float]], 
                                  scores: List[float], 
                                  save_path: str = None):
        """
        Plot precision-recall curve.
        """
        if not predictions or not ground_truth:
            return

        # Calculate precision and recall for different thresholds
        precisions = []
        recalls = []
        thresholds = np.linspace(0, 1, 100)

        for threshold in thresholds:
            filtered_preds = [pred for pred, score in zip(predictions, scores) if score >= threshold]
            metrics = self.calculate_metrics(filtered_preds, ground_truth)
            precisions.append(metrics['precision'])
            recalls.append(metrics['recall'])

        plt.figure(figsize=(8, 6))
        plt.plot(recalls, precisions)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path)
        plt.close()

    def calculate_metrics(self, predictions: List[List[float]], 
                         ground_truth: List[List[float]]) -> Dict[str, float]:
        """
        Calculate comprehensive metrics for object detection.
        """
        if not predictions or not ground_truth:
            return {
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "true_positives": 0,
                "false_positives": 0,
                "false_negatives": 0
            }

        # Calculate IoU matrix
        iou_matrix = np.zeros((len(predictions), len(ground_truth)))
        for i, pred in enumerate(predictions):
            for j, gt in enumerate(ground_truth):
                iou_matrix[i, j] = self.compute_iou(pred, gt)

        # Find best matches
        matched_preds = set()
        matched_gts = set()
        true_positives = 0

        for i in range(len(predictions)):
            best_iou = 0
            best_gt = -1

            for j in range(len(ground_truth)):
                if j not in matched_gts and iou_matrix[i, j] > best_iou:
                    best_iou = iou_matrix[i, j]
                    best_gt = j

            if best_iou >= self.iou_threshold:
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

def evaluate_model(detector: HybridDetector, image_dir: str, annotation_file: str, output_dir: str = None):
    """
    Evaluate the hybrid detector and generate comprehensive metrics.
    """
    metrics_calculator = DetectionMetrics()
    
    # Create output directory if it doesn't exist
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load annotations
    with open(annotation_file, 'r') as f:
        annotations = json.load(f)
    
    # Initialize metrics accumulators
    all_metrics = {
        "yolo": {"precision": [], "recall": [], "f1_score": [], "map": []},
        "detr": {"precision": [], "recall": [], "f1_score": [], "map": []},
        "hybrid": {"precision": [], "recall": [], "f1_score": [], "map": []}
    }
    
    # Process each image
    for idx, (image_name, gt_data) in enumerate(annotations.items()):
        image_path = str(Path(image_dir) / image_name)
        if not Path(image_path).exists():
            print(f"Warning: Image {image_path} not found")
            continue
        
        # Get predictions
        results = detector.detect(image_path)
        
        # Calculate metrics for each model
        for model_name in ["yolo", "detr", "hybrid"]:
            if model_name == "hybrid":
                pred_boxes = results["boxes"]
                pred_scores = results["scores"]
            else:
                pred_boxes = results[f"{model_name}_detections"]["boxes"]
                pred_scores = results[f"{model_name}_detections"]["scores"]
            
            # Calculate basic metrics
            metrics = metrics_calculator.calculate_metrics(pred_boxes, gt_data["boxes"])
            
            # Calculate mAP
            map_score = metrics_calculator.calculate_map(pred_boxes, gt_data["boxes"], pred_scores)
            
            # Store metrics
            for metric in ["precision", "recall", "f1_score"]:
                all_metrics[model_name][metric].append(metrics[metric])
            all_metrics[model_name]["map"].append(map_score)
            
            # Generate confusion matrix
            cm = metrics_calculator.generate_confusion_matrix(pred_boxes, gt_data["boxes"], pred_scores)
            
            if output_dir:
                # Create a simple, short filename using index
                safe_image_name = f"img_{idx:03d}"
                
                # Save confusion matrix plot
                cm_path = output_dir / f"{safe_image_name}_{model_name}_cm.png"
                metrics_calculator.plot_confusion_matrix(cm, str(cm_path))
                
                # Save precision-recall curve
                pr_path = output_dir / f"{safe_image_name}_{model_name}_pr.png"
                metrics_calculator.plot_precision_recall_curve(pred_boxes, gt_data["boxes"], pred_scores, str(pr_path))
                
                # Save mapping of indices to original filenames
                mapping_file = output_dir / "filename_mapping.txt"
                with open(mapping_file, 'a') as f:
                    f.write(f"{safe_image_name}: {image_name}\n")
    
    # Calculate average metrics
    final_metrics = {}
    for model_name in all_metrics:
        final_metrics[model_name] = {
            metric: np.mean(values) for metric, values in all_metrics[model_name].items()
        }
    
    return final_metrics

def main():
    # Initialize detector
    detector = HybridDetector()
    
    # Set paths for your dataset
    image_dir = "D:/New folder/Animal Recognition.v4i.yolov11/test/images"
    annotation_file = "animal_recognition_annotations.json"
    output_dir = "evaluation_results"
    
    # Evaluate model and get metrics
    metrics = evaluate_model(detector, image_dir, annotation_file, output_dir)
    
    # Print results
    print("\nEvaluation Results:")
    for model_name, model_metrics in metrics.items():
        print(f"\n{model_name.upper()} Metrics:")
        for metric_name, value in model_metrics.items():
            print(f"{metric_name}: {value:.4f}")

if __name__ == "__main__":
    main() 