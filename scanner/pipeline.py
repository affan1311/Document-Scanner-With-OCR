"""End-to-end scan: detect, rectify, enhance, read."""
from dataclasses import dataclass

import cv2
import numpy as np

from .detect import DETECTORS
from .ocr import ENGINES
from .process import enhance, four_point_transform


@dataclass
class ScanResult:
    corners: np.ndarray | None  # None means no page was found
    overlay: np.ndarray         # input with the detected outline
    scan: np.ndarray            # rectified and enhanced page
    text: str


def draw_outline(image, corners):
    out = image.copy()
    if corners is not None:
        thickness = max(2, image.shape[0] // 300)
        cv2.polylines(out, [corners.astype(np.int32)], True, (0, 255, 0), thickness)
        for point in corners.astype(int):
            cv2.circle(out, tuple(map(int, point)), thickness * 2, (0, 0, 255), -1)
    return out


def scan(image, detector="canny", mode="binary", engine=None):
    """Scan a BGR image. With no page found, the whole frame is processed."""
    corners = DETECTORS[detector](image)
    page = image if corners is None else four_point_transform(image, corners)
    result = enhance(page, mode)
    text = ENGINES[engine](result) if engine else ""
    return ScanResult(corners, draw_outline(image, corners), result, text)
