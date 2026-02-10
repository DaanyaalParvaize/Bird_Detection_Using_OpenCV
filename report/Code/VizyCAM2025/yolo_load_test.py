##
# @file yolo_load_test.py
# @brief Tests whether YOLOv8 model loads correctly.
##

from ultralytics import YOLO

try:
    model = YOLO("yolov8n.pt")
    print("YOLO model loaded successfully.")
except Exception as e:
    print("Model Load Error:", e)
