##
# @file led_test.py
# @brief Hardware LED blinking test for Raspberry Pi GPIO.
#
# This script verifies that the Raspberry Pi GPIO pins are functioning
# correctly by blinking an LED connected to GPIO17. 
# It is used as part of the hardware testing procedure for the VizyCam
# bird detection project.
#
# @details
# - Sets GPIO mode to BCM.
# - Configures pin 17 as output.
# - Toggles the LED ON/OFF at 1-second intervals.
#
# @note 
# Ensure that a 330 ohm resistor is connected in series with the LED.
#
# @author Daanyaal
# @date 2025
##

import RPi.GPIO as GPIO
import time

##
# @brief Configure GPIO settings.
#
# Sets the GPIO mode to BCM numbering and initializes pin 17
# as an output pin for controlling the LED.
##
GPIO.setmode(GPIO.BCM)
GPIO.setup(17, GPIO.OUT)

##
# @brief Infinite loop to blink the LED.
#
# The LED turns ON for one second and OFF for one second.
# This confirms that the GPIO pin delivers stable output signals.
##
while True:
    GPIO.output(17, GPIO.HIGH)   # Turn LED ON
    time.sleep(1)                # Wait 1 second
    GPIO.output(17, GPIO.LOW)    # Turn LED OFF
    time.sleep(1)                # Wait 1 second
