##
# @file python_env_test.py
# @brief Tests Python runtime and essential package imports.
##

try:
    import sys
    import cv2
    import torch
    print("Python environment OK.")
except Exception as e:
    print("Environment Error:", e)
