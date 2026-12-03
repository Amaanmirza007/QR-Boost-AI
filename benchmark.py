
import cv2
import csv
import time
import numpy as np

from pathlib import Path
from ai_scanner import scan_qr
from preprocessing import enhance_image
from features import extract_features

detector = cv2.QRCodeDetector()

dataset = Path("ai_dataset")

with open(dataset / "metadata.csv", newline="") as file:
    records = [
        row for row in csv.DictReader(file)
        if row["split"] == "test"
    ]


def decode(image):
    data, _, _ = detector.detectAndDecode(image)
    return data


def baseline_scan(image):
    return decode(image)


def fixed_scan(image):
    data = decode(image)

    if not data:
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )
        data = decode(cv2.medianBlur(gray, 3))

    return data


def rule_scan(image):
    data = decode(image)

    if data:
        return data

    brightness, contrast, sharpness, noise, entropy = (
        extract_features(image)
    )

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    if brightness < 50:
        processed = np.uint8(
            np.sqrt(gray.astype(np.float32) / 255) * 255
        )

    elif contrast < 30:
        processed = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        ).apply(gray)

    elif noise > 10:
        processed = cv2.medianBlur(gray, 3)

    else:
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])
        processed = cv2.filter2D(gray, -1, kernel)

    return decode(processed)


def ai_scan(image):
    data, _, _, _, _ = scan_qr(image)
    return data


def exhaustive_scan(image):
    data = decode(image)

    if data:
        return data

    for enhanced in enhance_image(image).values():
        data = decode(enhanced)

        if data:
            return data

    return ""


approaches = {
    "Baseline": baseline_scan,
    "Fixed Median": fixed_scan,
    "Rule Based": rule_scan,
    "AI Assisted": ai_scan,
    "Exhaustive": exhaustive_scan
}

results = {
    name: {"correct": 0, "times": []}
    for name in approaches
}

print("Benchmarking started...")
print("Total test images:", len(records))

for i, row in enumerate(records, start=1):

    image = cv2.imread(
        str(dataset / row["filename"])
    )

    if image is None:
        raise FileNotFoundError(row["filename"])

    expected = row["payload"]

    for name, function in approaches.items():

        start = time.perf_counter()

        data = function(image)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        results[name]["correct"] += int(
            data == expected
        )

        results[name]["times"].append(elapsed)

    if i % 24 == 0 or i == len(records):
        print(f"Processed {i}/{len(records)} images")


print("\n===== FINAL BENCHMARK RESULTS =====")

for name, result in results.items():

    correct = result["correct"]
    accuracy = correct / len(records) * 100
    avg_time = np.mean(result["times"])

    print(f"\n{name}")
    print("Correct:", correct, "/", len(records))
    print("Accuracy:", round(accuracy, 2), "%")
    print("Average time:", round(avg_time, 2), "ms")

print("\nBenchmark completed successfully!")
