"""Evaluation metrics: polygon IoU, character and word error rate."""
import cv2
import numpy as np


def quad_iou(predicted, truth):
    """IoU of two convex quadrilaterals. A missed detection scores 0."""
    if predicted is None:
        return 0.0
    a = cv2.convexHull(np.asarray(predicted, dtype=np.float32))
    b = cv2.convexHull(np.asarray(truth, dtype=np.float32))
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - intersection
    return float(intersection / union) if union > 0 else 0.0


def edit_distance(reference, hypothesis):
    """Levenshtein distance between two sequences."""
    previous = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, 1):
        current = [i]
        for j, h in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1]


def cer(reference, hypothesis):
    """Character error rate. Runs of whitespace count as one space."""
    reference, hypothesis = " ".join(reference.split()), " ".join(hypothesis.split())
    return edit_distance(reference, hypothesis) / max(1, len(reference))


def wer(reference, hypothesis):
    reference, hypothesis = reference.split(), hypothesis.split()
    return edit_distance(reference, hypothesis) / max(1, len(reference))
