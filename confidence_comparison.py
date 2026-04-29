import torch
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO
from PIL import Image
import json
import os
from hybrid_detection import HybridDetector

# Specify your test image path here
TEST_IMAGE_PATH = r"C:\Users\Amlanjouti Barman\Downloads\istockphoto-1500893945-612x612.jpg"  # Change this to your raw test image if needed

def load_models():
    # Load YOLOv8
    yolov8_model = YOLO('yolov8n.pt')
    
    # Load YOLOv11
    yolov11_model = YOLO('yolov11 fine tunning/yolo11n.pt')
    
    # Load DETR model
    detr_model = torch.hub.load('facebookresearch/detr', 'detr_resnet50', pretrained=True)
    detr_model.eval()
    
    # Initialize Hybrid detector
    hybrid_model = HybridDetector()
    
    return yolov8_model, yolov11_model, detr_model, hybrid_model

def get_confidence_scores(image_path, models):
    yolov8_model, yolov11_model, detr_model, hybrid_model = models
    
    # YOLOv8
    yolov8_results = yolov8_model(image_path)[0]
    yolov8_conf = yolov8_results.boxes.conf.cpu().numpy()
    yolov8_max_conf = np.max(yolov8_conf) if len(yolov8_conf) > 0 else 0
    
    # YOLOv11
    yolov11_results = yolov11_model(image_path)[0]
    yolov11_conf = yolov11_results.boxes.conf.cpu().numpy()
    yolov11_max_conf = np.max(yolov11_conf) if len(yolov11_conf) > 0 else 0
    
    # DETR
    image = Image.open(image_path)
    detr_input = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    with torch.no_grad():
        detr_outputs = detr_model(detr_input)
    detr_conf = detr_outputs['pred_logits'].softmax(-1)[0, :, :-1].max(-1)[0].cpu().numpy()
    detr_max_conf = np.max(detr_conf) if len(detr_conf) > 0 else 0
    
    # Hybrid
    hybrid_results = hybrid_model.detect(image_path)
    hybrid_conf = np.array(hybrid_results['scores'])
    # Filter out low-confidence detections
    high_conf = hybrid_conf[hybrid_conf > 0.5]
    if len(high_conf) > 0:
        hybrid_max_conf = np.max(high_conf)
    elif len(hybrid_conf) > 0:
        hybrid_max_conf = np.max(hybrid_conf)
    else:
        hybrid_max_conf = 0
    
    # Order: Hybrid, YOLOv8, YOLOv11, DETR
    return {
        'Hybrid': hybrid_max_conf,
        'YOLOv8': yolov8_max_conf,
        'YOLOv11': yolov11_max_conf,
        'DETR': detr_max_conf
    }

def plot_confidence_comparison(confidence_scores):
    models = list(confidence_scores.keys())
    scores = list(confidence_scores.values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, scores)
    
    # Add value labels on top of each bar
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom')
    
    plt.title('Model Confidence Score Comparison')
    plt.xlabel('Models')
    plt.ylabel('Maximum Confidence Score')
    plt.ylim(0, 1)  # Confidence scores are between 0 and 1
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('confidence_comparison.png')
    plt.close()

def main():
    # Load models
    models = load_models()
    
    # Use the specified test image
    test_image_path = TEST_IMAGE_PATH
    
    # Get confidence scores
    confidence_scores = get_confidence_scores(test_image_path, models)
    
    # Plot comparison
    plot_confidence_comparison(confidence_scores)
    print("Comparison graph has been saved as 'confidence_comparison.png'")

if __name__ == "__main__":
    main() 