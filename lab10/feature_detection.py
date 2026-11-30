import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt


def show_results(image_path, original):
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    images = [("Original", original), ("Grayscale", gray)]

    _, axes = plt.subplots(1, 2, num=f"{image_path.name}: grayscale")
    for axis, (label, image) in zip(axes, images):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        axis.imshow(image, cmap="gray")
        axis.set_title(label)
        axis.axis("off")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Lab 10 feature detection")
    parser.add_argument("images", nargs="+", type=Path, help="ATU1.jpeg and a second image")
    args = parser.parse_args()
    for path in args.images:
        original = cv2.imread(str(path))
        if original is None:
            parser.error(f"Could not open image: {path}")
        show_results(path, original)


if __name__ == "__main__":
    main()
