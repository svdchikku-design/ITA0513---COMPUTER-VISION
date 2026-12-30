import cv2
import numpy as np

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

lower = np.array([0, 0, 0])
upper = np.array([180, 255, 80])
mask = cv2.inRange(hsv, lower, upper)
background = cv2.bitwise_and(image, image, mask=mask)

cv2.imshow("Original Image", image)
cv2.imshow("Mask", mask)
cv2.imshow("Background Subtraction", background)
cv2.waitKey(0)
cv2.destroyAllWindows()
