import cv2
import pytesseract

# Windows: location of the installed Tesseract OCR program
import os
path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(path):
    pytesseract.pytesseract.tesseract_cmd = path

video = cv2.VideoCapture("text_video.mp4")
if not video.isOpened():
    raise SystemExit("text_video.mp4 not found. Keep it in the same folder as this file.")

count = 0
last = ""
while True:
    ret, frame = video.read()
    if not ret:
        break
    if count % 5 == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        text = pytesseract.image_to_string(thresh).strip()
        if text and text != last:
            print("Detected Text:", text)
            last = text
    count += 1
    cv2.imshow("Video Text Extraction", frame)
    if cv2.waitKey(100) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()
