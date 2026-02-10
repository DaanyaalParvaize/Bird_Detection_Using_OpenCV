"""
/**
 * @file bird_realtime_inference_pi.py
 * @brief Real-time bird detection and classification on Raspberry Pi using TFLite.
 *
 * This script performs real-time image acquisition using PiCamera2,
 * runs inference using a TensorFlow Lite model, controls an external LED
 * via GPIO based on confidence threshold, logs results, and optionally
 * stores detected bird images.
 *
 * Hardware:
 *  - Raspberry Pi
 *  - PiCamera2
 *  - External LED connected to GPIO
 *
 * Software:
 *  - TensorFlow Lite Runtime
 *  - OpenCV
 *  - NumPy
 *
 * @author Daanyaal
 * @date 2026
 */
"""

# ============================================================
# Imports
# ============================================================

import time
import os
import cv2
import numpy as np
import tflite_runtime.interpreter as tflite
from picamera2 import Picamera2
import RPi.GPIO as GPIO

# ============================================================
# Configuration Parameters
# ============================================================

/**
 * @brief Path to TensorFlow Lite model file.
 */
MODEL_PATH = "model.tflite"

/**
 * @brief Path to class labels file.
 */
LABEL_PATH = "labels.txt"

/**
 * @brief Confidence threshold below which output is considered "No bird".
 */
THRESHOLD = 0.6

/**
 * @brief GPIO pin (BCM mode) used to control the LED.
 */
LED_PIN = 18

/**
 * @brief Directory where detected bird images are stored.
 */
IMAGES_DIR = "captured_images"

# ============================================================
# Directory Setup
# ============================================================

/**
 * @brief Create image storage directory if it does not exist.
 */
os.makedirs(IMAGES_DIR, exist_ok=True)

# ============================================================
# Load Class Labels
# ============================================================

/**
 * @brief Load classification labels from text file.
 */
with open(LABEL_PATH, "r") as f:
    labels = [line.strip() for line in f.readlines()]

# ============================================================
# Load TensorFlow Lite Model
# ============================================================

/**
 * @brief Initialize TFLite interpreter.
 */
interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

/**
 * @brief Retrieve model input and output tensor details.
 */
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

/**
 * @brief Extract expected input resolution from model.
 */
_, height, width, _ = input_details[0]['shape']

# ============================================================
# GPIO Setup (LED)
# ============================================================

/**
 * @brief Configure GPIO pin for LED output.
 */
GPIO.setmode(GPIO.BCM)
GPIO.setup(LED_PIN, GPIO.OUT)
GPIO.output(LED_PIN, GPIO.LOW)

# ============================================================
# Camera Setup
# ============================================================

/**
 * @brief Initialize PiCamera2 instance.
 */
picam2 = Picamera2()

/**
 * @brief Configure camera preview settings.
 */
config = picam2.create_preview_configuration(
    main={"format": "RGB888", "size": (640, 480)}
)
picam2.configure(config)
picam2.start()

/**
 * @brief Allow camera sensor to stabilize.
 */
time.sleep(1)

# ============================================================
# Main Inference Loop
# ============================================================

while True:
    /**
     * @brief Capture a frame from the camera (RGB format).
     */
    frame = picam2.capture_array()

    /**
     * @brief Convert frame to BGR for OpenCV visualization.
     */
    display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # --------------------------------------------------------
    # Preprocessing
    # --------------------------------------------------------

    /**
     * @brief Resize image to model input resolution.
     */
    img = cv2.resize(frame, (width, height))

    /**
     * @brief Expand dimensions and cast to model input type.
     */
    input_data = np.expand_dims(img, axis=0).astype(
        input_details[0]["dtype"]
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    /**
     * @brief Set model input tensor and invoke inference.
     */
    interpreter.set_tensor(
        input_details[0]['index'], input_data
    )
    interpreter.invoke()

    /**
     * @brief Retrieve output probabilities.
     */
    output_data = interpreter.get_tensor(
        output_details[0]['index']
    )[0]

    # --------------------------------------------------------
    # Post-processing
    # --------------------------------------------------------

    /**
     * @brief Determine highest-confidence prediction.
     */
    top_idx = int(np.argmax(output_data))
    top_conf = float(output_data[top_idx])
    top_label = (
        labels[top_idx] if top_idx < len(labels) else "Unknown"
    )

    # --------------------------------------------------------
    # Decision Logic & LED Control
    # --------------------------------------------------------

    if top_conf < THRESHOLD:
        /**
         * @brief Case: No confident bird detected.
         */
        display_text = "No bird"
        color = (0, 0, 255)
        GPIO.output(LED_PIN, GPIO.LOW)
        image_filename = ""
    else:
        /**
         * @brief Case: Bird detected with sufficient confidence.
         */
        display_text = f"{top_label} ({top_conf:.2f})"
        color = (0, 255, 0)
        GPIO.output(LED_PIN, GPIO.HIGH)

        /**
         * @brief Save detected frame with timestamp.
         */
        ts = time.strftime("%Y%m%d_%H%M%S")
        image_filename = f"frame_{ts}.jpg"
        image_path = os.path.join(IMAGES_DIR, image_filename)
        cv2.imwrite(image_path, display_frame)

    # --------------------------------------------------------
    # Visual Overlay (Localization Box)
    # --------------------------------------------------------

    /**
     * @brief Draw fixed central bounding box for visual guidance.
     */
    h, w, _ = display_frame.shape
    box_w, box_h = int(w * 0.7), int(h * 0.7)
    x1 = w // 2 - box_w // 2
    y1 = h // 2 - box_h // 2
    x2 = x1 + box_w
    y2 = y1 + box_h

    cv2.rectangle(
        display_frame, (x1, y1), (x2, y2),
        (255, 255, 0), 2
    )

    # --------------------------------------------------------
    # Logging
    # --------------------------------------------------------

    /**
     * @brief Append inference result to log file.
     */
    with open("results.log", "a") as f:
        f.write(
            f"{time.time()},"
            f"{top_conf:.4f},"
            f"{top_label},"
            f"{display_text},"
            f"{image_filename}\n"
        )

    # --------------------------------------------------------
    # Display Output
    # --------------------------------------------------------

    /**
     * @brief Render prediction text on frame.
     */
    cv2.putText(
        display_frame, display_text, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2
    )

    /**
     * @brief Show live camera feed.
     */
    cv2.imshow("MyBirdProject", display_frame)

    /**
     * @brief Exit loop when 'q' is pressed.
     */
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ============================================================
# Cleanup
# ============================================================

/**
 * @brief Stop camera, release resources, and reset GPIO.
 */
picam2.stop()
cv2.destroyAllWindows()
GPIO.output(LED_PIN, GPIO.LOW)
GPIO.cleanup()
