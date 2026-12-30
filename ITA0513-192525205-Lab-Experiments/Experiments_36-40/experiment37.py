import cv2
import numpy as np

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

lower = np.array([5, 80, 80])
upper = np.array([35, 255, 255])
mask = cv2.inRange(hsv, lower, upper)
foreground = cv2.bitwise_and(image, image, mask=mask)

cv2.imshow("Original Image", image)
cv2.imshow("Mask", mask)
cv2.imshow("Foreground Extraction", foreground)
cv2.waitKey(0)
cv2.destroyAllWindows()
