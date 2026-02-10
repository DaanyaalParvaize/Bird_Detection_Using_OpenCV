##
# @file realtime_test.py
# @brief Real-time detection test from camera feed.
##

from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Could not read frame.")
        break

    results = model(frame)
    annotated = results[0].plot()
    cv2.imshow("Real-Time Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
