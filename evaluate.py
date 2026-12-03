
import cv2
from pathlib import Path
from preprocessing import enhance_image

detector = cv2.QRCodeDetector()

total = 0
baseline_correct = 0
enhanced_correct = 0

expected = "QR Boost AI Test"

for path in sorted(Path("dataset").glob("*.png")):

    image = cv2.imread(str(path))

    if image is None:
        continue

    total += 1

    # Baseline QR recognition
    data, _, _ = detector.detectAndDecode(image)

    baseline = data == expected
    baseline_correct += int(baseline)

    # Test image enhancement techniques
    successful_methods = []

    for name, enhanced in enhance_image(image).items():

        result, _, _ = detector.detectAndDecode(enhanced)

        if result == expected:
            successful_methods.append(name)

    recovered = baseline or bool(successful_methods)
    enhanced_correct += int(recovered)

    print(f"\nImage: {path.name}")
    print("Baseline:", "SUCCESS" if baseline else "FAILED")
    print("Successful methods:", successful_methods)

    if not baseline and recovered:
        print("RECOVERED BY IMAGE PROCESSING!")

# Calculate final accuracy
if total:

    baseline_accuracy = baseline_correct / total * 100
    enhanced_accuracy = enhanced_correct / total * 100

    print("\n===== FINAL RESULTS =====")
    print("Total images:", total)
    print("Baseline correct:", baseline_correct)
    print("Enhanced correct:", enhanced_correct)
    print("Baseline accuracy:", round(baseline_accuracy, 2), "%")
    print("Enhanced accuracy:", round(enhanced_accuracy, 2), "%")
    print("Additional recoveries:", enhanced_correct - baseline_correct)
    print("Improvement:", round(enhanced_accuracy - baseline_accuracy, 2),
          "percentage points")

else:
    print("No dataset images found.")
