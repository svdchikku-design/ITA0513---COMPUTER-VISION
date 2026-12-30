import cv2
import matplotlib.pyplot as plt

image = cv2.imread("image.jpg")
if image is None:
    raise SystemExit("image.jpg not found. Keep it in the same folder as this file.")


def analyze_histogram(img):
    plt.figure(figsize=(10, 5))
    colors = ("blue", "green", "red")
    for i, color in enumerate(colors):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256])
        plt.plot(hist, color=color, label=color.title() + " Channel")
        mean = img[:, :, i].mean()
        print(f"{color.title()} channel - mean level: {mean:.2f}")
    plt.title("Color Histogram Analysis")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")
    plt.legend()
    plt.show()


analyze_histogram(image)
