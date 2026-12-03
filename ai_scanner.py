
import cv2
import pickle
import time
import tkinter as tk

from tkinter import filedialog
from features import extract_features
from preprocessing import (
    grayscale,
    apply_clahe,
    apply_gamma,
    apply_median,
    apply_sharpening
)

# Load trained AI model
with open("qr_model.pkl", "rb") as file:
    model = pickle.load(file)

detector = cv2.QRCodeDetector()


def scan_qr(image):

    start = time.perf_counter()

    # Step 1: Try original image
    data, _, _ = detector.detectAndDecode(image)

    method = "Original"
    processed = image
    confidence = None

    # Step 2: Use AI if baseline fails
    if not data:

        features = extract_features(image)

        method = model.predict([features])[0]

        confidence = float(
            max(model.predict_proba([features])[0])
        )

        gray = grayscale(image)

        # Step 3: Apply AI-selected enhancement
        methods = {
            "Grayscale": lambda: gray,
            "CLAHE": lambda: apply_clahe(gray),
            "Gamma Correction": lambda: apply_gamma(gray),
            "Median Filtering": lambda: apply_median(gray),
            "Sharpening": lambda: apply_sharpening(gray)
        }

        if method in methods:

            processed = methods[method]()

            data, _, _ = detector.detectAndDecode(
                processed
            )

    elapsed = (time.perf_counter() - start) * 1000

    return data, method, confidence, processed, elapsed


# Test AI scanner
if __name__ == "__main__":

    root = tk.Tk()
    root.withdraw()

    path = filedialog.askopenfilename(
        title="Select QR Image",
        filetypes=[("Images", "*.png *.jpg *.jpeg")]
    )

    root.destroy()

    if not path:
        exit()

    image = cv2.imread(path)

    if image is None:
        print("Invalid image")
        exit()

    data, method, confidence, processed, elapsed = scan_qr(image)

    print("\n===== QR-BOOST AI RESULTS =====")

    print("Selected method:", method)

    if confidence is not None:
        print("Model confidence:",
              round(confidence * 100, 2), "%")
    else:
        print("AI not required")

    if data:
        print("Status: SUCCESS")
        print("Decoded content:", data)
    else:
        print("Status: FAILED")

    print("Processing time:",
          round(elapsed, 2), "ms")

    cv2.imshow("Original Image", image)
    cv2.imshow("AI Processed Image", processed)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
