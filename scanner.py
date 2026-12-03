
import cv2
import tkinter as tk
from tkinter import filedialog

# Select a QR code photograph
root = tk.Tk()
root.withdraw()

path = filedialog.askopenfilename(
    title="Select QR Code Image",
    filetypes=[("Images", "*.jpg *.jpeg *.png")]
)

if not path:
    print("No image selected.")
    exit()

# Read the image
image = cv2.imread(path)

if image is None:
    print("Unable to open image.")
    exit()

# Initialize QR code detector
detector = cv2.QRCodeDetector()

# Detect and decode QR code
data, points, _ = detector.detectAndDecode(image)

if data:
    print("QR Code detected successfully!")
    print("Decoded content:", data)

    if points is not None:
        points = points.astype(int).reshape(-1, 2)

        cv2.polylines(
            image, [points], True, (0, 255, 0), 3
        )
else:
    print("QR Code recognition failed.")

# Resize preview for display
height, width = image.shape[:2]
scale = min(900 / width, 700 / height, 1)

preview = cv2.resize(
    image, (int(width * scale), int(height * scale))
)

# Display result
cv2.imshow("QR-Boost - Baseline Scanner", preview)
cv2.waitKey(0)
cv2.destroyAllWindows()
