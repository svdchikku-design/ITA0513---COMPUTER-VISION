import cv2

video = cv2.VideoCapture("video.mp4")
if not video.isOpened():
    raise SystemExit("video.mp4 not found. Keep it in the same folder as this file.")

frames = []
while True:
    ret, frame = video.read()
    if not ret:
        break
    frames.append(frame)
video.release()
frames = frames[::-1]
print("Playing", len(frames), "frames in reverse slow motion")

for frame in frames:
    cv2.imshow("Reverse Slow Motion Video", frame)
    if cv2.waitKey(300) & 0xFF == 27:
        break
cv2.destroyAllWindows()
