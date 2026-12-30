import cv2
import numpy as np

height = int(input("Enter image height: "))
width = int(input("Enter image width: "))
image = np.full((height, width, 3), 255, dtype=np.uint8)
s = min(height, width) // 10

cv2.rectangle(image, (0, 0), (s, s), (0, 0, 0), -1)
cv2.rectangle(image, (width - s, 0), (width, s), (255, 0, 0), -1)
cv2.rectangle(image, (0, height - s), (s, height), (0, 255, 0), -1)
cv2.rectangle(image, (width - s, height - s), (width, height), (0, 0, 255), -1)

cv2.imshow("Colored Corner Boxes", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
