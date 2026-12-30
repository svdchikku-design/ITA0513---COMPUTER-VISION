import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
image = cv2.imread("group.jpg")
if image is None:
    raise SystemExit("group.jpg not found. Keep it in the same folder as this file.")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=8,
                                      minSize=(60, 60))
print("Number of Faces Detected:", len(faces))

for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

cv2.imshow("Face Count", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
