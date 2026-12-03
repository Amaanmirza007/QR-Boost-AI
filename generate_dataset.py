
import cv2
import numpy as np
from pathlib import Path

# Create dataset folder
Path("dataset").mkdir(exist_ok=True)

# Load original QR code
image = cv2.imread("test_qr.png")

if image is None:
    raise FileNotFoundError("test_qr.png not found")

rng = np.random.default_rng(42)

# 1. Generate dark images
for level in [0.02, 0.04, 0.08, 0.12]:
    dark = (image.astype(np.float32) * level).astype(np.uint8)
    cv2.imwrite(f"dataset/dark_{level}.png", dark)

# 2. Generate blurred images
for sigma in [3, 5, 7, 9]:
    blur = cv2.GaussianBlur(image, (0, 0), sigma)
    cv2.imwrite(f"dataset/blur_{sigma}.png", blur)

# 3. Generate low-contrast images
for level in [0.01, 0.02, 0.04, 0.08]:
    low = image.astype(np.float32) * level + 120
    cv2.imwrite(
        f"dataset/contrast_{level}.png",
        low.astype(np.uint8)
    )

# 4. Generate noisy images
for level in [20, 40, 60, 80]:
    noise = rng.normal(0, level, image.shape[:2])

    noisy = image.astype(np.float32) + noise[:, :, None]
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)

    cv2.imwrite(f"dataset/noise_{level}.png", noisy)

print("16 challenging QR images generated successfully!")
