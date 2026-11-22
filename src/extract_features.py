import cv2
import numpy as np


def extract_color_histogram(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [30, 32],
        [0, 180, 0, 256]
    )

    cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)

    return hist.flatten().astype(np.float32)


def extract_block_histogram(image_path, grid_size=(2, 2)):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Resize to ensure consistent block sizes
    image = cv2.resize(image, (256, 256))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    rows, cols = grid_size
    height, width = hsv.shape[:2]

    block_h = height // rows
    block_w = width // cols

    features = []

    for r in range(rows):
        for c in range(cols):
            block = hsv[
                r * block_h:(r + 1) * block_h,
                c * block_w:(c + 1) * block_w
            ]

            hist = cv2.calcHist(
                [block],
                [0, 1],
                None,
                [30, 32],
                [0, 180, 0, 256]
            )

            cv2.normalize(
                hist,
                hist,
                alpha=1,
                norm_type=cv2.NORM_L1
            )

            features.extend(hist.flatten())

    return np.array(features, dtype=np.float32)

