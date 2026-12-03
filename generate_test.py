
import cv2
import numpy as np

image = cv2.imread("test_qr.png")

# Dark image
dark = (image.astype(np.float32) * 0.12).astype(np.uint8)
cv2.imwrite("dark_qr.png", dark)

# Blurry image
blur = cv2.GaussianBlur(image, (15, 15), 4)
cv2.imwrite("blur_qr.png", blur)

# Low contrast image
low_contrast = (image.astype(np.float32) * 0.06 + 120).astype(np.uint8)
cv2.imwrite("low_contrast_qr.png", low_contrast)

print("Three test images generated successfully!")
