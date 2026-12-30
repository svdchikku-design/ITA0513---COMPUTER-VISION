import cv2
import matplotlib.pyplot as plt
import numpy as np

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
kernel = np.ones((9, 9), np.uint8)
result = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(binary, cmap="gray", vmin=0, vmax=255)
plt.title("Binary Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(result, cmap="gray", vmin=0, vmax=255)
plt.title("Closing Operation")
plt.axis("off")

plt.show()
