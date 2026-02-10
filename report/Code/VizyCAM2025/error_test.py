##
# @file error_test.py
# @brief Simulates error handling for camera and model failures.
##

from ultralytics import YOLO
import cv2

try:
    model = YOLO("missing_model.pt")  # Intentional error
except Exception as e:
    print("Model Load Error (expected):", e)

cap = cv2.VideoCapture(99)  # wrong camera index

ret, frame = cap.read()
if not ret:
    print("Camera Error: No input received (expected).")
