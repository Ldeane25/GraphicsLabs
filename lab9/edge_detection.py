import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt


def plot_images(title, images, rows, columns):
    plt.figure(figsize=(5 * columns, 3 * rows))
    plt.suptitle(title)
    for position, (label, image) in enumerate(images, start=1):
        plt.subplot(rows, columns, position)
        plt.imshow(image, cmap="gray")
        plt.title(label)
        plt.axis("off")
    plt.tight_layout()


def threshold_sobel(sobel_sum, threshold):
    binary_edges = np.zeros(sobel_sum.shape, dtype=np.uint8)
    rows, columns = sobel_sum.shape
    for row in range(rows):
        for column in range(columns):
            if sobel_sum[row, column] >= threshold:
                binary_edges[row, column] = 1
    return binary_edges


def manual_edges(gray):
    rows, columns = gray.shape
    edges = np.zeros(gray.shape, dtype=np.uint16)
    for row in range(rows):
        for column in range(columns):
            pixel = int(gray[row, column])
            if column + 1 < columns:
                edges[row, column] += abs(int(gray[row, column + 1]) - pixel)
            if row + 1 < rows:
                edges[row, column] += abs(int(gray[row + 1, column]) - pixel)
    return edges


def main():
    parser = argparse.ArgumentParser(description="Lab 9: Edge Detection with OpenCV")
    default_image = Path(__file__).with_name("ATU.jpeg")
    if not default_image.is_file() and default_image.with_suffix(".jpg").is_file():
        default_image = default_image.with_suffix(".jpg")
    parser.add_argument("image", nargs="?", type=Path, default=default_image)
    parser.add_argument("--preview", action="store_true", help="Open the single-image OpenCV window first")
    parser.add_argument("--canny", nargs=2, type=int, default=(100, 200),
                        metavar=("LOW", "HIGH"), help="Canny thresholds (default: 100 200)")
    args = parser.parse_args()
    low, high = args.canny
    if not 0 <= low < high:
        parser.error("Canny thresholds must satisfy 0 <= LOW < HIGH.")

    original = cv2.imread(str(args.image))
    if original is None:
        parser.error(f"Could not open {args.image}. Add the Moodle image or pass an image path.")

    if args.preview:
        cv2.imshow("Original image", original)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    plot_images("Grayscale conversion", [("Original", rgb), ("Grayscale", gray)], 2, 1)
    blurred = {}
    for size in (3, 5, 9, 13):
        blurred[size] = cv2.GaussianBlur(gray, (size, size), 0)

    plot_images(
        "Gaussian blur comparison",
        [("Original", rgb), ("Grayscale", gray), ("3 x 3", blurred[3]), ("13 x 13", blurred[13])],
        2, 2,
    )
    plot_images(
        "Gaussian kernel trials",
        [(f"{size} x {size}", image) for size, image in blurred.items()],
        2, 2,
    )
    edge_input = blurred[5]
    sobel_x = cv2.Sobel(edge_input, cv2.CV_64F, 1, 0, ksize=5)
    sobel_y = cv2.Sobel(edge_input, cv2.CV_64F, 0, 1, ksize=5)
    # Take absolute values so both light-to-dark and dark-to-light edges contribute.
    sobel_sum = np.abs(sobel_x) + np.abs(sobel_y)

    plot_images(
        "Sobel derivatives",
        [("X derivative (vertical edges)", np.abs(sobel_x)),
         ("Y derivative (horizontal edges)", np.abs(sobel_y))],
        1, 2,
    )
    plot_images("Combined Sobel edges", [("Sum of absolute derivatives", sobel_sum)], 1, 1)
    canny = cv2.Canny(edge_input, low, high)
    plot_images("Canny edge detection", [(f"Thresholds {low} and {high}", canny)], 1, 1)
    plot_images(
        "Thresholded Sobel edges",
        [(f"Threshold {value}", threshold_sobel(sobel_sum, value)) for value in (500, 1500, 3000)],
        1, 3,
    )
    plot_images(
        "Manual first derivative",
        [("Sum of neighbouring pixel differences", manual_edges(edge_input))],
        1, 1,
    )
    plt.show()


if __name__ == "__main__":
    main()
