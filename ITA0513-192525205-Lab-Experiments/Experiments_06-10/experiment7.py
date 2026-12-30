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


def play(title, delay):
    print("Playing:", title, "- delay", delay, "ms")
    for frame in frames:
        cv2.imshow(title, frame)
        if cv2.waitKey(delay) & 0xFF == 27:
            break
    cv2.destroyAllWindows()


print("Total frames:", len(frames))
play("Normal Video", 100)
play("Slow Motion", 300)
play("Fast Motion", 30)
