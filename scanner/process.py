"""Perspective rectification and scan enhancement."""
import cv2
import numpy as np

from .detect import order_points


def four_point_transform(image, corners):
    """Warp the quadrilateral `corners` to a flat top-down rectangle."""
    tl, tr, br, bl = order_points(corners)
    width = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    height = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    width, height = max(width, 2), max(height, 2)
    source = np.array([tl, tr, br, bl], dtype=np.float32)
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                      dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC)


def remove_shadows(image):
    """Divide out the illumination, estimated as the page without its text."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # Estimate on a quarter-size copy: much faster, and illumination is smooth.
    small = cv2.resize(grey, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    small = cv2.dilate(small, np.ones((5, 5), np.uint8))
    small = cv2.medianBlur(small, 21)
    background = cv2.resize(small, (grey.shape[1], grey.shape[0]))
    return cv2.divide(grey, background, scale=255)


def binarize(grey):
    """Adaptive threshold for a clean black-on-white scan."""
    block = max(15, (min(grey.shape[:2]) // 30) | 1)  # odd, scales with resolution
    denoised = cv2.GaussianBlur(grey, (3, 3), 0)
    return cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, 15)


MODES = ("binary", "grey", "colour")


def enhance(page, mode="binary"):
    if mode == "colour":
        return page
    grey = remove_shadows(page)
    return grey if mode == "grey" else binarize(grey)
