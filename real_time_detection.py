import cv2
import torch
import numpy as np
from PIL import Image
from hybrid_detection import HybridDetector
import time
import os
import winsound  # For Windows alert sound
from datetime import datetime

class ElephantDetector:
    def __init__(self):
        try:
            # Initialize hybrid detector with your trained model
            yolo_model_path = "runs/detect/train/weights/best.pt"  
            if not os.path.exists(yolo_model_path):
                print(f"Warning: YOLO model not found at {yolo_model_path}, using default model")
                yolo_model_path = "yolov8n.pt"
            
            self.detector = HybridDetector(yolo_model_path=yolo_model_path)
            self.last_alert_time = 0  # For controlling alert frequency
            self.alert_cooldown = 3  # Seconds between alerts
            
           
            
            print("Model initialized successfully!")
            
        except Exception as e:
            print(f"Error initializing model: {str(e)}")
            raise

    def is_elephant(self, class_id):
        
        return class_id == 20

    def send_alert(self):
        print("Attempting to send alert...") # Added for debugging
        current_time = time.time()
        if current_time - self.last_alert_time >= self.alert_cooldown:
            try:
                # Play a more noticeable alert sound (higher frequency and longer duration)
                winsound.Beep(2000, 1000)  # Frequency: 2000Hz, Duration: 1000ms
                
                # Print alert message with timestamp
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"\n[ALERT] Elephant detected! Time: {timestamp}")
                print("⚠️ ALERT: Elephant detected! Please check the camera feed! ⚠️")
                
                self.last_alert_time = current_time
            except Exception as e:
                print(f"Error playing alert sound: {str(e)}")
                print("Please check if your system volume is on and speakers are working.")

    def process_frame(self, frame):
        try:
            # Get detections from hybrid model
            # The detector.detect() method should return results including YOLO's original output
            results = self.detector.detect(frame)
            
            # Get YOLO specific results including names
            yolo_results_obj = self.detector.yolo_model(frame)[0] # Get YOLO results object directly
            yolo_names = yolo_results_obj.names # Access class names from YOLO results object

            # Check for elephants in YOLO detections
            yolo_boxes = results["yolo_detections"]["boxes"]
            yolo_classes = results["yolo_detections"]["classes"]
            yolo_scores = results["yolo_detections"]["scores"]
            
            # Draw all detections
            for box, score, cls in zip(yolo_boxes, yolo_scores, yolo_classes):
                x1, y1, x2, y2 = map(int, box)
                
                # Get the class name using the YOLO names dictionary
                class_name = yolo_names.get(int(cls), f"Class {int(cls)}") # Get name from dict or use a default

                print(f"Detected object - Class ID: {cls}, Is elephant?: {self.is_elephant(int(cls))}") # Added for debugging

                # Check if it's an elephant
                if self.is_elephant(int(cls)): # Ensure comparison is with integer class ID
                    # Draw red box for elephants
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"Elephant: {score:.2f}", (x1, y1 - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    self.send_alert()
                    
                    # Add a visual alert overlay
                    cv2.putText(frame, "ALERT: Elephant Detected!", (10, 60),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                else:
                    # Draw green box for other objects with actual class name
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{class_name}: {score:.2f}", (x1, y1 - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Add status text
            cv2.putText(frame, "Press 'q' to quit", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            return frame
            
        except Exception as e:
            print(f"Error processing frame: {str(e)}")
            return frame

    def run(self):
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                raise Exception("Could not open camera")
            
            print("Camera opened successfully. Press 'q' to quit.")
            print("Alert system is active - you will hear a beep when an elephant is detected.")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error reading frame from camera")
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Display the frame
                cv2.imshow("Elephant Detection", processed_frame)
                
                # Break loop on 'q' press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
        except Exception as e:
            print(f"Error in main loop: {str(e)}")
        finally:
            if 'cap' in locals():
                cap.release()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        detector = ElephantDetector()
        detector.run()
    except Exception as e:
        print(f"Fatal error: {str(e)}") 