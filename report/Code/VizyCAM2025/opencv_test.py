##
# @file opencv_test.py
# @brief Tests if OpenCV can read and display an image.
##

import cv2

img = cv2.imread("test_image.jpg")
if img is None:
    print("Could not read image.")
else:
    print("OpenCV is working.")
