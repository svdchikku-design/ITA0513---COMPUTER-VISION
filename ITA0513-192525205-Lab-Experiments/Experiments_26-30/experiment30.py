import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
image = cv2.imread("person.jpg")
if image is None:
    raise SystemExit("person.jpg not found. Keep it in the same folder as this file.")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
faces = face_cascade.detectMultiScale(gray, 1.1, 5)

count = 0
for (x, y, w, h) in faces:
    top = y + h // 2
    mouth = gray[top:y + h, x:x + w]
    smiles = smile_cascade.detectMultiScale(mouth, 1.1, 20)
    for (sx, sy, sw, sh) in smiles:
        cv2.rectangle(image, (x + sx, top + sy), (x + sx + sw, top + sy + sh),
                      (0, 255, 0), 2)
        count += 1
print("Smiles detected:", count)

cv2.imshow("Smile Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
