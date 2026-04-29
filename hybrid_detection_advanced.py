import torch
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from transformers import DetrImageProcessor, DetrForObjectDetection
from typing import List, Dict, Tuple
from pathlib import Path
import torch.nn.functional as F
from torchvision.ops import nms

class HybridDetectorAdvanced:
    def __init__(self, yolo_model_path: str = "yolov8n.pt", detr_model_name: str = "facebook/detr-resnet-50",
                 yolo_conf_threshold: float = 0.25, detr_conf_threshold: float = 0.7, iou_threshold: float = 0.5, nms_iou: float = 0.5):
        self.yolo_model = YOLO(yolo_model_path)
        self.detr_processor = DetrImageProcessor.from_pretrained(detr_model_name)
        self.detr_model = DetrForObjectDetection.from_pretrained(detr_model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.detr_model.to(self.device)
        self.detr_model.eval()
        self.yolo_conf_threshold = yolo_conf_threshold
        self.detr_conf_threshold = detr_conf_threshold
        self.iou_threshold = iou_threshold
        self.nms_iou = nms_iou

    def compute_iou(self, box1, box2):
        x1, y1, x2, y2 = box1
        x1g, y1g, x2g, y2g = box2
        xi1, yi1 = max(x1, x1g), max(y1, y1g)
        xi2, yi2 = min(x2, x2g), min(y2, y2g)
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (x2g - x1g) * (y2g - y1g)
        union = box1_area + box2_area - inter_area
        return inter_area / union if union > 0 else 0

    def classwise_fusion(self, yolo_boxes, yolo_scores, yolo_classes, detr_boxes, detr_scores, detr_classes):
        # Group by class
        all_boxes, all_scores, all_classes = [], [], []
        classes = set(yolo_classes + detr_classes)
        for cls in classes:
            y_boxes = [b for b, c in zip(yolo_boxes, yolo_classes) if c == cls]
            y_scores = [s for s, c in zip(yolo_scores, yolo_classes) if c == cls]
            d_boxes = [b for b, c in zip(detr_boxes, detr_classes) if c == cls]
            d_scores = [s for s, c in zip(detr_scores, detr_classes) if c == cls]
            boxes = y_boxes + d_boxes
            scores = y_scores + d_scores
            classes_ = [cls] * len(boxes)
            # NMS for this class
            if boxes:
                boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
                scores_tensor = torch.tensor(scores, dtype=torch.float32)
                keep = nms(boxes_tensor, scores_tensor, self.nms_iou)
                for idx in keep:
                    all_boxes.append(boxes[idx])
                    all_scores.append(scores[idx])
                    all_classes.append(cls)
        return all_boxes, all_scores, all_classes

    def detect(self, image_input):
        if isinstance(image_input, str):
            image_bgr = cv2.imread(image_input)
            if image_bgr is None:
                raise ValueError(f"Could not read image from path: {image_input}")
        else:
            image_bgr = image_input
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        # YOLOv8 detection
        yolo_results = self.yolo_model(image_bgr)[0]
        yolo_boxes = yolo_results.boxes.xyxy.cpu().numpy().tolist()
        yolo_scores = yolo_results.boxes.conf.cpu().numpy().tolist()
        yolo_classes = yolo_results.boxes.cls.cpu().numpy().tolist()
        # Filter YOLO detections
        valid_yolo = [(box, score, cls) for box, score, cls in zip(yolo_boxes, yolo_scores, yolo_classes) if score > self.yolo_conf_threshold]
        if valid_yolo:
            yolo_boxes, yolo_scores, yolo_classes = zip(*valid_yolo)
            yolo_boxes, yolo_scores, yolo_classes = list(yolo_boxes), list(yolo_scores), list(yolo_classes)
        else:
            yolo_boxes, yolo_scores, yolo_classes = [], [], []
        # DETR detection
        inputs = self.detr_processor(images=pil_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.detr_model(**inputs)
        target_sizes = torch.tensor([pil_image.size[::-1]])
        detr_results = self.detr_processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=self.detr_conf_threshold)[0]
        detr_boxes = detr_results["boxes"].cpu().numpy().tolist()
        detr_scores = detr_results["scores"].cpu().numpy().tolist()
        detr_classes = detr_results["labels"].cpu().numpy().tolist()
        # Classwise fusion + NMS
        fused_boxes, fused_scores, fused_classes = self.classwise_fusion(
            yolo_boxes, yolo_scores, yolo_classes, detr_boxes, detr_scores, detr_classes
        )
        return {
            "boxes": fused_boxes,
            "scores": fused_scores,
            "classes": fused_classes,
            "yolo_detections": {"boxes": yolo_boxes, "scores": yolo_scores, "classes": yolo_classes},
            "detr_detections": {"boxes": detr_boxes, "scores": detr_scores, "classes": detr_classes}
        }

    def visualize(self, image_path: str, results: Dict, output_path: str = None):
        image = cv2.imread(image_path)
        for box, score, cls in zip(results["boxes"], results["scores"], results["classes"]):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, f"{int(cls)}: {score:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        if output_path:
            cv2.imwrite(output_path, image)
        cv2.imshow("Hybrid Detection Results", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

# Optional: For even better fusion, you can use Weighted Boxes Fusion (WBF) from ensemble-boxes
# from ensemble_boxes import weighted_boxes_fusion
# pip install ensemble-boxes
# Replace classwise_fusion with WBF logic if desired

if __name__ == "__main__":
    detector = HybridDetectorAdvanced(
        yolo_model_path="yolov8n.pt",
        detr_model_name="facebook/detr-resnet-50",
        yolo_conf_threshold=0.25,  # Tune this
        detr_conf_threshold=0.7,   # Tune this
        iou_threshold=0.5,         # Tune this
        nms_iou=0.5                # Tune this
    )
    image_path = r"D:\New folder\Animal Recognition.v4i.yolov11\train\images\af_tr12_jpg.rf.91a327a75f605050ca8a8505d0718c0b.jpg"
    results = detector.detect(image_path)
    detector.visualize(image_path, results, "hybrid_advanced_result.jpg")
    print(f"Fused detections: {len(results['boxes'])}") 