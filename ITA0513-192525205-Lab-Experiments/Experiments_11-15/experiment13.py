import cv2
import matplotlib.pyplot as plt
import numpy as np

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
rows, cols = rgb.shape[:2]
points1 = np.float32([[50, 50], [200, 50], [50, 200]])
points2 = np.float32([[10, 100], [200, 50], [100, 250]])
matrix = cv2.getAffineTransform(points1, points2)
result = cv2.warpAffine(rgb, matrix, (cols, rows))

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(result)
plt.title("Affine Transformed Image")
plt.axis("off")

plt.show()
