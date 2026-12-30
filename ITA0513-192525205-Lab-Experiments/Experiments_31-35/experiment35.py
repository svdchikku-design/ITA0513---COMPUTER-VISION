import cv2

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")
text = input("Enter text to display: ")

cv2.putText(image, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1,
            (255, 255, 255), 2)

cv2.imshow("Text Display Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
