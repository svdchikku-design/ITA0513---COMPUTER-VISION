import cv2
import numpy as np

height = int(input("Enter image height: "))
width = int(input("Enter image width: "))
image = np.full((height, width, 3), 255, dtype=np.uint8)

start_point = (width // 4, height // 4)
end_point = (3 * width // 4, 3 * height // 4)
cv2.rectangle(image, start_point, end_point, (255, 0, 0), 3)

cv2.imshow("Rectangle Shape", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
