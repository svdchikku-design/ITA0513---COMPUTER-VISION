import cv2
import matplotlib.pyplot as plt
import numpy as np

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
h, w = rgb.shape[:2]
points1 = np.float32([[50, 50], [w - 50, 50], [50, h - 50], [w - 50, h - 50]])
points2 = np.float32([[0, 0], [w, 0], [60, h - 60], [w - 60, h]])
matrix = cv2.getPerspectiveTransform(points1, points2)
result = cv2.warpPerspective(rgb, matrix, (w, h))

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(result)
plt.title("Perspective Transformed Image")
plt.axis("off")

plt.show()
