
import requests
import sys

BASE_URL = "http://127.0.0.1:8000"

ENDPOINTS = [
    ("/", "Root"),
    ("/health/", "Health"),
    ("/api/status", "API Status"),
    ("/dataset/info", "Dataset Information"),
    ("/prediction/status", "Prediction"),
    ("/model-comparison/status", "Model Comparison"),
]


def test_api():
    print("\n================================")
    print("     TERRASPECTRA API TEST")
    print("================================\n")

    passed = 0
    failed = 0

    for endpoint, name in ENDPOINTS:
        url = BASE_URL + endpoint

        try:
            response = requests.get(url, timeout=10)

            if response.status_code < 400:
                print(f"[PASS] {name}: HTTP {response.status_code}")
                passed += 1
            else:
                print(f"[FAIL] {name}: HTTP {response.status_code}")
                print("       ", response.text[:200])
                failed += 1

        except requests.exceptions.RequestException as error:
            print(f"[ERROR] {name}: {error}")
            failed += 1

    print("\n================================")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print("================================\n")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    test_api()
