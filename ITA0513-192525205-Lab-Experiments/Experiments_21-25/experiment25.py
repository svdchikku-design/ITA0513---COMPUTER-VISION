import cv2
import numpy as np

watch = cv2.imread("watch.jpg")
if watch is None:
    raise SystemExit("watch.jpg not found. Keep it in the same folder as this file.")
scene = cv2.imread("test.jpg")
if scene is None:
    raise SystemExit("test.jpg not found. Keep it in the same folder as this file.")

orb = cv2.ORB_create(2000)
kp1, des1 = orb.detectAndCompute(cv2.cvtColor(watch, cv2.COLOR_BGR2GRAY), None)
kp2, des2 = orb.detectAndCompute(cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), None)

matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)
good = [m for m in matches if m.distance < 50]
print("Good matches:", len(good))

found = scene.copy()
if len(good) >= 10:
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    h, w = watch.shape[:2]
    box = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    box = cv2.perspectiveTransform(box, matrix)
    cv2.polylines(found, [np.int32(box)], True, (0, 0, 255), 3)
    print("Watch recognized")
else:
    print("Watch not found")

result = cv2.drawMatches(watch, kp1, scene, kp2, good[:25], None, flags=2)
cv2.imshow("Feature Matches", result)
cv2.imshow("Recognized Watch", found)
cv2.waitKey(0)
cv2.destroyAllWindows()
