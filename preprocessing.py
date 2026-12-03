
import cv2
import numpy as np

# Convert image to grayscale
def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# Improve local contrast
def apply_clahe(gray):
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    return clahe.apply(gray)


# Improve brightness
def apply_gamma(gray, gamma=0.5):
    normalized = gray.astype(np.float32) / 255.0
    corrected = np.power(normalized, gamma)
    return (corrected * 255).astype(np.uint8)


# Remove image noise
def apply_median(gray):
    return cv2.medianBlur(gray, 3)


# Enhance image edges
def apply_sharpening(gray):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    return cv2.filter2D(gray, -1, kernel)


# Generate enhanced versions
def enhance_image(image):
    gray = grayscale(image)

    return {
        "Grayscale": gray,
        "CLAHE": apply_clahe(gray),
        "Gamma Correction": apply_gamma(gray),
        "Median Filtering": apply_median(gray),
        "Sharpening": apply_sharpening(gray)
    }
