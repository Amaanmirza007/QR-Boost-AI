
import cv2
import csv
from pathlib import Path
from collections import Counter
from features import extract_features
from preprocessing import enhance_image

detector = cv2.QRCodeDetector()

dataset = Path("ai_dataset")
records = []
counts = Counter()

with open(dataset / "metadata.csv", newline="") as file:
    metadata = list(csv.DictReader(file))

total = len(metadata)

for i, row in enumerate(metadata, start=1):

    filename = row["filename"]
    expected = row["payload"]

    image = cv2.imread(str(dataset / filename))

    if image is None:
        raise FileNotFoundError(filename)

    # Extract image features
    features = extract_features(image)

    # Test original image
    data, _, _ = detector.detectAndDecode(image)

    baseline = data == expected
    successful_methods = []

    if baseline:
        label = "Original"

    else:

        # Test all enhancement techniques
        for name, enhanced in enhance_image(image).items():

            result, _, _ = detector.detectAndDecode(
                enhanced
            )

            if result == expected:
                successful_methods.append(name)

        # Assign training label
        if successful_methods:
            label = successful_methods[0]
        else:
            label = "Unrecoverable"

    counts[label] += 1

    records.append([
        filename,
        expected,
        row["condition"],
        row["split"],
        *features,
        int(baseline),
        label,
        "|".join(successful_methods)
    ])

    if i % 50 == 0 or i == total:
        print(f"Processed {i}/{total} images")

# Save labelled dataset
with open("training_data.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "filename",
        "payload",
        "condition",
        "split",
        "brightness",
        "contrast",
        "sharpness",
        "noise",
        "entropy",
        "baseline_success",
        "label",
        "successful_methods"
    ])

    writer.writerows(records)

print("\n===== DATASET LABELLING RESULTS =====")

print("Total labelled images:", len(records))

for label, count in counts.most_common():
    print(f"{label}: {count}")

print("\nDataset saved as training_data.csv")
print("Data labelling completed successfully!")
