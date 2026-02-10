##
# @file test_runner.py
# @brief Automation script to run all hardware and software tests sequentially.
#
# This script automatically executes every test in the project:
# - Python environment test
# - OpenCV test
# - YOLO model loading test
# - Real-time inference test
# - Error handling test
#
# Each test is run in isolation and its results are displayed clearly.
##

import subprocess
import sys

tests = [
    "python_env_test.py",
    "opencv_test.py",
    "yolo_load_test.py",
    "realtime_test.py",
    "error_test.py"
]

def run_test(filename):
    print(f"\n==============================")
    print(f"Running test: {filename}")
    print("==============================")
    try:
        result = subprocess.run(
            ["python3", filename],
            capture_output=True,
            text=True,
            timeout=30
        )
        print(result.stdout)

        if result.returncode != 0:
            print(f"[FAIL] {filename} returned error code {result.returncode}")
            print(result.stderr)
            return False
        else:
            print(f"[PASS] {filename} executed successfully.")
            return True

    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT] {filename} timed out.")
        return False

    except Exception as e:
        print(f"[ERROR] Unexpected failure while executing {filename}: {e}")
        return False


print("=== AUTOMATED TEST RUNNER STARTED ===")

for test in tests:
    success = run_test(test)
    if not success:
        print(f"\n[STOP] Automation stopped due to failure in {test}")
        sys.exit(1)

print("\n=== ALL TESTS COMPLETED SUCCESSFULLY ===")
