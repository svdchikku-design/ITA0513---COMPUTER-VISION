import cv2
import matplotlib.pyplot as plt
import numpy as np

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
corners = cv2.cornerHarris(np.float32(gray), 2, 3, 0.04)
corners = cv2.dilate(corners, None)
marked = rgb.copy()
marked[corners > 0.01 * corners.max()] = [255, 0, 0]

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(marked)
plt.title("Harris Corner Detection")
plt.axis("off")

plt.show()
