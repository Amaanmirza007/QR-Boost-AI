
import cv2
import numpy as np
import qrcode
import csv
from pathlib import Path

Path("ai_dataset").mkdir(exist_ok=True)

rng = np.random.default_rng(42)
records = []

for i in range(60):

    payload = f"QR-Boost-AI-{i:03d}"

    qr = qrcode.QRCode(
        box_size=8,
        border=4
    )

    qr.add_data(payload)
    qr.make(fit=True)

    image = np.array(
        qr.make_image().convert("L")
    )

    # Generate different degradation levels
    for j in range(3):

        brightness = rng.uniform(0.01, 0.25)
        contrast = rng.uniform(0.01, 0.15)
        sigma = rng.uniform(2, 10)
        noise_level = rng.uniform(20, 100)

        variants = {
            "dark": image.astype(np.float32) * brightness,

            "contrast": image.astype(np.float32) * contrast + 120,

            "blur": cv2.GaussianBlur(image, (0, 0), sigma),

            "noise": image.astype(np.float32) +
                     rng.normal(0, noise_level, image.shape)
        }

        for condition, degraded in variants.items():

            degraded = np.clip(
                degraded, 0, 255
            ).astype(np.uint8)

            filename = f"qr_{i:03d}_{condition}_{j}.png"

            cv2.imwrite(
                f"ai_dataset/{filename}",
                degraded
            )

            split = "train" if i < 48 else "test"

            records.append([
                filename,
                payload,
                condition,
                split
            ])

with open("ai_dataset/metadata.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "filename",
        "payload",
        "condition",
        "split"
    ])

    writer.writerows(records)

print("AI dataset generated successfully!")
print("Unique QR codes: 60")
print("Total images:", len(records))
print("Training images: 576")
print("Testing images: 144")
