
import cv2
import tkinter as tk
from tkinter import filedialog
from preprocessing import enhance_image

root = tk.Tk()
root.withdraw()

path = filedialog.askopenfilename(
    title="Select QR Image",
    filetypes=[("Images", "*.jpg *.jpeg *.png")]
)

if not path:
    exit()

image = cv2.imread(path)

if image is None:
    print("Invalid image.")
    exit()

detector = cv2.QRCodeDetector()

# Test original image
print("\n--- BASELINE RESULT ---")

data, _, _ = detector.detectAndDecode(image)

if data:
    print("SUCCESS:", data)
else:
    print("FAILED")

# Test image processing techniques
print("\n--- ENHANCEMENT RESULTS ---")

results = enhance_image(image)

for name, enhanced in results.items():

    data, _, _ = detector.detectAndDecode(enhanced)

    if data:
        print(name, ": SUCCESS")
        print("Decoded content:", data)
    else:
        print(name, ": FAILED")

    h, w = enhanced.shape[:2]
    scale = min(600 / w, 600 / h, 1)

    preview = cv2.resize(
        enhanced,
        (int(w * scale), int(h * scale))
    )

    cv2.imshow(name, preview)

cv2.waitKey(0)
cv2.destroyAllWindows()
