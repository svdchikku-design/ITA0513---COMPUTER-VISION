import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
image = cv2.imread("person.jpg")
if image is None:
    raise SystemExit("person.jpg not found. Keep it in the same folder as this file.")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 5)

count = 0
for (x, y, w, h) in faces:
    upper = gray[y:y + int(h * 0.6), x:x + w]
    eyes = eye_cascade.detectMultiScale(upper, 1.1, 5)
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(image, (x + ex, y + ey), (x + ex + ew, y + ey + eh),
                      (255, 0, 0), 2)
        count += 1
print("Eyes detected:", count)

cv2.imshow("Eye Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
