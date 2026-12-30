import cv2

car_cascade = cv2.CascadeClassifier("cars.xml")
if car_cascade.empty():
    raise SystemExit("cars.xml not found. Keep it in the same folder as this file.")
video = cv2.VideoCapture("vehicle_video.mp4")
if not video.isOpened():
    raise SystemExit("vehicle_video.mp4 not found. Keep it in the same folder as this file.")

while True:
    ret, frame = video.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cars = car_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3,
                                        minSize=(40, 40))
    for (x, y, w, h) in cars:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imshow("Vehicle Detection", frame)
    if cv2.waitKey(30) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()
