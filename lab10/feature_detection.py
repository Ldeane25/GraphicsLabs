import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt


def show_results(image_path, original):
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    images = [("Original", original), ("Grayscale", gray)]

    response = cv2.cornerHarris(gray, 2, 3, 0.04)
    response = cv2.dilate(response, None)
    for threshold in (0.01, 0.05, 0.10):
        img_harris = original.copy()
        img_harris[response > threshold * response.max()] = (0, 0, 255)
        images.append((f"Harris ({threshold:.2f})", img_harris))

    for max_corners in (25, 50, 100):
        corners = cv2.goodFeaturesToTrack(gray, max_corners, 0.01, 10)
        img_shi_tomasi = original.copy()
        if corners is not None:
            corners = corners.astype(np.int32)
            for corner in corners:
                x, y = corner.ravel()
                cv2.circle(img_shi_tomasi, (int(x), int(y)), 10, (0, 255, 0), -1)
        images.append((f"Shi–Tomasi (max {max_corners})", img_shi_tomasi))

    orb = cv2.ORB_create()
    keypoints, _ = orb.detectAndCompute(gray, None)
    img_orb = cv2.drawKeypoints(original, keypoints, None, color=(255, 0, 0))
    images.append((f"ORB ({len(keypoints)} keypoints)", img_orb))

    figure, axes = plt.subplots(3, 3, figsize=(12, 8), num=f"{image_path}: feature detection")
    for axis in axes.flat:
        axis.axis("off")
    for axis, (label, image) in zip(axes.flat, images):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        axis.imshow(image, cmap="gray")
        axis.set_title(label)
    figure.tight_layout()


def main():
    parser = argparse.ArgumentParser(description="Lab 10 feature detection")
    parser.add_argument("images", nargs="+", type=Path, help="ATU1.jpeg and a second image")
    args = parser.parse_args()
    for path in args.images:
        original = cv2.imread(str(path))
        if original is None:
            parser.error(f"Could not open image: {path}")
        show_results(path, original)
    plt.show()


if __name__ == "__main__":
    main()
