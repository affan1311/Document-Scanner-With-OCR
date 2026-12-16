"""Generate a SYNTHETIC test set to check that the code works.

These are rendered pages, not photographs. Report results from real photos.
"""
import json
from pathlib import Path

import cv2
import numpy as np

WORDS = ("the student report shows that image processing improves document quality "
         "before optical character recognition reads every printed line of text on "
         "a flat page under different light and background conditions").split()


def render_page(rng, width=850, height=1100):
    page = np.full((height, width, 3), 245, np.uint8)
    lines = []
    for i in range(18):
        line = " ".join(rng.choice(WORDS, 6))
        while cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0] > width - 140:
            line = line.rsplit(" ", 1)[0]
        cv2.putText(page, line, (70, 110 + i * 52), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (25, 25, 25), 2, cv2.LINE_AA)
        lines.append(line)
    return page, "\n".join(lines)


def photograph(rng, page):
    """Place the page on a dark desk with tilt, a lighting gradient and noise."""
    h, w = 1600, 1200
    desk = np.full((h, w, 3), rng.integers(30, 90, 3), np.uint8)
    ph, pw = page.shape[:2]
    base = np.float32([[175, 250], [1025, 250], [1025, 1350], [175, 1350]])
    corners = (base + rng.uniform(-110, 110, (4, 2))).astype(np.float32)
    source = np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]])
    matrix = cv2.getPerspectiveTransform(source, corners)
    warped = cv2.warpPerspective(page, matrix, (w, h))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), matrix, (w, h))
    photo = np.where(mask[..., None] > 127, warped, desk).astype(np.float32)
    shade = np.linspace(1.0, rng.uniform(0.55, 0.9), w, dtype=np.float32)
    if rng.random() < 0.5:
        shade = shade[::-1]
    photo = photo * shade[None, :, None] + rng.normal(0, 4, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8), corners


def main(count=10, root=Path("sample_data")):
    rng = np.random.default_rng(7)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "text").mkdir(exist_ok=True)
    truth = {}
    for i in range(count):
        page, text = render_page(rng)
        photo, corners = photograph(rng, page)
        name = f"synthetic_{i:02d}"
        cv2.imwrite(str(root / "images" / f"{name}.jpg"), photo)
        (root / "text" / f"{name}.txt").write_text(text, encoding="utf-8")
        truth[f"{name}.jpg"] = corners.tolist()
    (root / "corners.json").write_text(json.dumps(truth, indent=2))
    print(f"Wrote {count} synthetic samples to {root}")


if __name__ == "__main__":
    main()
