"""Document boundary detection: two methods that are compared in evaluate.py.

Both return a (4, 2) float32 array ordered TL, TR, BR, BL in the coordinates
of the input image, or None when no plausible page is found.
"""
import cv2
import numpy as np

WORK_HEIGHT = 500          # detection runs on a downscaled copy (speed, less noise)
MIN_AREA_RATIO = 0.15      # a page must cover at least this much of the frame
MAX_AREA_RATIO = 0.98      # a "page" filling the whole frame is a failed threshold


def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    # Sort clockwise around the centre (image y axis points down), then start
    # at the corner nearest the origin. Works for strongly rotated pages too.
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    pts = pts[np.argsort(angles)]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def _downscale(image):
    scale = min(1.0, WORK_HEIGHT / image.shape[0])
    if scale < 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image, scale


def _grey_blur(image):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(grey, (5, 5), 0)


def canny_mask(image):
    grey = _grey_blur(image)
    # Thresholds follow the image's own contrast instead of being fixed.
    high, _ = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.Canny(grey, 0.5 * high, high)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)


def threshold_mask(image):
    grey = _grey_blur(image)
    _, mask = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    # Close fills the text holes inside the page; open cuts thin background links.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _largest_quad(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = mask.shape[0] * mask.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
        hull = cv2.convexHull(contour)
        area_ratio = cv2.contourArea(hull) / frame_area
        if area_ratio < MIN_AREA_RATIO:
            break
        if area_ratio > MAX_AREA_RATIO:
            continue
        perimeter = cv2.arcLength(hull, True)
        for eps in (0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(hull, eps * perimeter, True)
            if len(approx) == 4:
                return approx.reshape(4, 2)
    return None


def _detect(image, make_mask):
    small, scale = _downscale(image)
    quad = _largest_quad(make_mask(small))
    if quad is None:
        return None
    return order_points(quad / scale)


def detect_canny(image):
    return _detect(image, canny_mask)


def detect_threshold(image):
    return _detect(image, threshold_mask)


DETECTORS = {"canny": detect_canny, "threshold": detect_threshold}
