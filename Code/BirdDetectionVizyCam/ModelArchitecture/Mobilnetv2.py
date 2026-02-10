"""
@file mobilenetv2_inference.py
@brief Embedded MobileNetV2 inference pipeline using TensorFlow Lite.

This script implements a complete end-to-end image classification pipeline
based on the MobileNetV2 architecture for embedded systems. It is designed
for execution on resource-constrained hardware such as the Raspberry Pi 5,
with optional acceleration via a dedicated AI-HAT (NPU).

The pipeline covers:
- Model loading (TensorFlow Lite)
- Image preprocessing (MobileNetV2-compatible)
- On-device inference
- Confidence-based decision logic
- Monitoring output suitable for logging and deployment

@author
Daanyaal Parvaize

@date
2026

@note
This implementation aligns with the MobileNetV2 architecture described in:
Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018.
"""

import cv2
import numpy as np
import tensorflow.lite as tflite
import time

# ----------------------------------------------------------------------
# Configuration Parameters
# ----------------------------------------------------------------------

## Input image resolution expected by MobileNetV2
IMG_WIDTH = 224
IMG_HEIGHT = 224

## Confidence threshold for valid bird detection
CONFIDENCE_THRESHOLD = 0.60

## Path to TensorFlow Lite model
MODEL_PATH = "mobilenetv2_bird.tflite"

## Path to test image (used for demonstration / testing)
TEST_IMAGE_PATH = "test_image.jpg"

# ----------------------------------------------------------------------
# Model Loading
# ----------------------------------------------------------------------

def load_tflite_model(model_path: str) -> tflite.Interpreter:
    """
    @brief Load and initialize the TensorFlow Lite interpreter.

    This function loads the TensorFlow Lite model and allocates
    the required tensors. If hardware acceleration is available
    (e.g., AI-HAT), the interpreter will use it automatically.

    @param model_path Path to the .tflite model file.
    @return Initialized TensorFlow Lite interpreter.
    """
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


# ----------------------------------------------------------------------
# Image Preprocessing
# ----------------------------------------------------------------------

def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    @brief Preprocess input image for MobileNetV2 inference.

    The preprocessing steps follow the MobileNetV2 specification:
    - Resize to 224x224
    - Convert BGR to RGB
    - Normalize pixel values to [-1, 1]
    - Add batch dimension

    @param frame Input image in BGR format.
    @return Preprocessed image tensor with shape (1, 224, 224, 3).
    """
    frame = cv2.resize(frame, (IMG_WIDTH, IMG_HEIGHT))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype(np.float32)
    frame = (frame / 127.5) - 1.0
    return np.expand_dims(frame, axis=0)


# ----------------------------------------------------------------------
# Inference Logic
# ----------------------------------------------------------------------

def run_inference(interpreter: tflite.Interpreter,
                  input_data: np.ndarray) -> tuple:
    """
    @brief Execute inference using the TensorFlow Lite interpreter.

    This function feeds the preprocessed image tensor into the
    model, triggers inference, and retrieves the output probabilities.

    @param interpreter Initialized TensorFlow Lite interpreter.
    @param input_data Preprocessed input tensor.
    @return Tuple containing (predicted_class, confidence_score).
    """
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()

    output_data = interpreter.get_tensor(output_details[0]["index"])[0]
    predicted_class = int(np.argmax(output_data))
    confidence = float(np.max(output_data))

    return predicted_class, confidence


# ----------------------------------------------------------------------
# Monitoring / Decision Logic
# ----------------------------------------------------------------------

def evaluate_detection(predicted_class: int, confidence: float) -> None:
    """
    @brief Evaluate inference result using a confidence threshold.

    This function implements a simple decision rule commonly used
    in embedded monitoring systems. Only predictions exceeding the
    predefined confidence threshold are considered valid detections.

    @param predicted_class Index of the predicted class.
    @param confidence Confidence score of the prediction.
    """
    timestamp = int(time.time())

    if confidence >= CONFIDENCE_THRESHOLD:
        print(f"[{timestamp}] Bird detected | "
              f"Class: {predicted_class} | "
              f"Confidence: {confidence:.3f}")
    else:
        print(f"[{timestamp}] No bird detected | "
              f"Confidence: {confidence:.3f}")


# ----------------------------------------------------------------------
# Main Execution
# ----------------------------------------------------------------------

def main() -> None:
    """
    @brief Main execution function.

    Loads the TensorFlow Lite model, reads an input image, performs
    preprocessing, executes inference, and evaluates the result.
    This structure mirrors the deployment logic used in the
    embedded monitoring system.
    """
    print("Loading TensorFlow Lite model...")
    interpreter = load_tflite_model(MODEL_PATH)

    print("Reading input image...")
    frame = cv2.imread(TEST_IMAGE_PATH)
    if frame is None:
        raise FileNotFoundError("Input image not found.")

    print("Preprocessing image...")
    input_tensor = preprocess_frame(frame)

    print("Running inference...")
    predicted_class, confidence = run_inference(interpreter, input_tensor)

    print("Evaluating result...")
    evaluate_detection(predicted_class, confidence)


# ----------------------------------------------------------------------
# Entry Point
# ----------------------------------------------------------------------

if __name__ == "__main__":
    main()
