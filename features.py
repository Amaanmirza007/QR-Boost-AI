
import cv2
import numpy as np


def extract_features(image):

    # Convert to grayscale
    if image.ndim == 3:
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )
    else:
        gray = image

    # 1. Brightness
    brightness = np.mean(gray)

    # 2. Contrast
    contrast = np.std(gray)

    # 3. Sharpness
    sharpness = cv2.Laplacian(
        gray, cv2.CV_64F
    ).var()

    # 4. Noise estimation
    blurred = cv2.medianBlur(gray, 3)

    noise = np.mean(
        np.abs(
            gray.astype(np.float32) -
            blurred.astype(np.float32)
        )
    )

    # 5. Entropy
    histogram = np.bincount(
        gray.ravel(), minlength=256
    ).astype(np.float64)

    probability = histogram / histogram.sum()
    probability = probability[probability > 0]

    entropy = -np.sum(
        probability * np.log2(probability)
    )

    return [
        float(brightness),
        float(contrast),
        float(sharpness),
        float(noise),
        float(entropy)
    ]


# Test feature extraction
if __name__ == "__main__":

    image = cv2.imread("test_qr.png")

    if image is None:
        raise FileNotFoundError("test_qr.png not found")

    features = extract_features(image)

    names = [
        "Brightness",
        "Contrast",
        "Sharpness",
        "Noise",
        "Entropy"
    ]

    print("\n===== IMAGE FEATURES =====")

    for name, value in zip(names, features):
        print(f"{name}: {value:.4f}")

    print("\nFeature extraction successful!")
