##
# @file camera_test.py
# @brief Test script for verifying VizyCam / Raspberry Pi camera functionality.
#
# This script triggers the Raspberry Pi camera to capture a test image
# using the `libcamera-jpeg` command. 
# It is part of the basic hardware verification process before deploying
# the full bird detection module.
#
# @details
# - Uses Raspberry Pi OS 'libcamera' stack.
# - Captures a single JPEG using the default camera.
# - Saves output as 'test_image.jpg' in the working directory.
#
# @note 
# Make sure the camera ribbon cable is connected correctly
# and the camera interface is enabled via `raspi-config`.
#
# @author Daanyaal
# @date 2025
##

import os

##
# @brief Captures a test JPEG image.
#
# Executes a system-level command to trigger the camera module.
# The resulting image file can be used to validate camera performance.
##
os.system("libcamera-jpeg -o test_image.jpg")
