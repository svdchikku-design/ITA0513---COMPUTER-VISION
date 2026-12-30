import cv2
import matplotlib.pyplot as plt

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")

rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
height, width = rgb.shape[:2]
big = cv2.resize(rgb, (width * 2, height * 2), interpolation=cv2.INTER_LINEAR)
small = cv2.resize(rgb, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
print("Original size:", width, "x", height)
print("Enlarged size:", width * 2, "x", height * 2)
print("Reduced size:", width // 2, "x", height // 2)

plt.figure(figsize=(15, 4))

plt.subplot(1, 3, 1)
plt.imshow(rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(big)
plt.title("Enlarged Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(small)
plt.title("Reduced Image")
plt.axis("off")

plt.show()
