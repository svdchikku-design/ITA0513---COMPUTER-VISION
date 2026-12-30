import cv2

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")

original = image.copy()
roi = image[50:200, 50:200].copy()
image[250:400, 300:450] = roi

cv2.imshow("Original Image", original)
cv2.imshow("Region of Interest", roi)
cv2.imshow("Copied Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
