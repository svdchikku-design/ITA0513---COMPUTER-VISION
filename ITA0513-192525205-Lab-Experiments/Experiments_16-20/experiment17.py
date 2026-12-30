import cv2

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")

overlay = image.copy()
h, w = image.shape[:2]
cv2.putText(overlay, "Saai Vardhan D", (w // 2 - 160, h - 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
result = cv2.addWeighted(overlay, 0.6, image, 0.4, 0)

cv2.imshow("Original Image", image)
cv2.imshow("Watermarked Image", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
