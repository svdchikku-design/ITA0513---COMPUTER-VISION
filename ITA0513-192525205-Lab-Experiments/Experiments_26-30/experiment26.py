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
frames.reverse()

height, width = frames[0].shape[:2]
output = cv2.VideoWriter("reverse_video.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"), 10, (width, height))
for frame in frames:
    output.write(frame)
output.release()
print("reverse_video.mp4 created with", len(frames), "frames")

for frame in frames:
    cv2.imshow("Reverse Video", frame)
    if cv2.waitKey(100) & 0xFF == 27:
        break
cv2.destroyAllWindows()
