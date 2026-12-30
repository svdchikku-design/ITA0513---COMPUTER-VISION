import cv2
import matplotlib.pyplot as plt

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
sx = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
sy = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
sobel = cv2.addWeighted(sx, 0.5, sy, 0.5, 0)

plt.figure(figsize=(20, 4))

plt.subplot(1, 4, 1)
plt.imshow(gray, cmap="gray", vmin=0, vmax=255)
plt.title("Gray Image")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(sx, cmap="gray", vmin=0, vmax=255)
plt.title("Sobel X")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(sy, cmap="gray", vmin=0, vmax=255)
plt.title("Sobel Y")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(sobel, cmap="gray", vmin=0, vmax=255)
plt.title("Sobel Edge Detection")
plt.axis("off")

plt.show()
