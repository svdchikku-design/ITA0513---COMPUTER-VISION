import cv2
import matplotlib.pyplot as plt

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
rotated = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(rotated)
plt.title("270 Degree Rotation")
plt.axis("off")

plt.show()
