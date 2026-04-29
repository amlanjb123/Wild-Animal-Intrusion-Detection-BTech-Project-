import torch
import cv2
import numpy as np
from ultralytics import YOLO
import os

class YoloV8Detector:
    def __init__(self, yolo_model_path: str = "yolov8n.pt"):
        # Initialize YOLOv8
        self.yolo_model = YOLO(yolo_model_path)

    def detect_and_visualize(self, image_path: str, output_path: str = None):
        """Perform YOLOv8 detection on an image and visualize results.

        Args:
            image_path: Path to the input image file.
            output_path: Path to save the visualized image. If None, display the image.
        """
        # Read the image
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            print(f"Error: Could not read image from path: {image_path}")
            return

        # Perform YOLOv8 detection
        # Setting verbose=False to avoid printing detection details to console by default
        results = self.yolo_model(image_bgr, verbose=False)[0]

        # Extract YOLOv8 boxes and scores
        yolo_boxes = results.boxes.xyxy.cpu().numpy().tolist()
        yolo_scores = results.boxes.conf.cpu().numpy().tolist()

        # Print detection info for debugging
        print(f"Number of detections: {len(yolo_boxes)}")
        if len(yolo_scores) > 0:
            print(f"First few scores: {yolo_scores[:5]}")

        # Visualize results
        image_with_detections = image_bgr.copy()
        
        # Draw a test text to check cv2.putText
        cv2.putText(image_with_detections, "Test", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        for box, score in zip(yolo_boxes, yolo_scores):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(image_with_detections, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image_with_detections, f"Score: {score:.2f}", (x1, y1 + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if output_path:
            try:
                cv2.imwrite(output_path, image_with_detections)
                print(f"Detection results saved to {output_path}")
            except Exception as e:
                print(f"Error saving image to {output_path}: {e}")
        else:
            cv2.imshow("YOLOv8 Detection Results", image_with_detections)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

def main():
    # Initialize YOLOv8 detector
    detector = YoloV8Detector()

    # Example usage for a single image
    # Replace with your actual test image path
    test_image_path = r"D:\New folder\Animal Recognition.v4i.yolov11\train\images\af_tr12_jpg.rf.91a327a75f605050ca8a8505d0718c0b.jpg"
    output_image_path = "yolov8_detection_result.jpg"

    # Ensure the output directory exists if necessary
    output_dir = os.path.dirname(output_image_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    detector.detect_and_visualize(test_image_path, output_image_path)

if __name__ == "__main__":
    main() 