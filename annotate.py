"""Click the 4 page corners of each photo to build ground truth.

Keys: r = redo, n = accept (after 4 clicks), k = skip, q = quit.
Writes <dataset>/corners.json.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="dataset")
    root = Path(parser.parse_args().dataset)
    store = root / "corners.json"
    corners = json.loads(store.read_text()) if store.exists() else {}
    images = sorted(p for p in (root / "images").glob("*")
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    points = []

    def on_click(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow("annotate")
    cv2.setMouseCallback("annotate", on_click)

    for path in images:
        if path.name in corners:
            continue
        image = cv2.imread(str(path))
        if image is None:
            continue
        scale = min(1.0, 800 / image.shape[0], 1400 / image.shape[1])
        small = cv2.resize(image, None, fx=scale, fy=scale)
        points.clear()
        while True:
            view = small.copy()
            for point in points:
                cv2.circle(view, point, 5, (0, 0, 255), -1)
            if len(points) > 1:
                cv2.polylines(view, [np.array(points)], len(points) == 4, (0, 255, 0), 2)
            cv2.putText(view, path.name, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("annotate", view)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("r"):
                points.clear()
            elif key == ord("k"):
                break
            elif key == ord("q"):
                return
            elif key == ord("n") and len(points) == 4:
                corners[path.name] = [[x / scale, y / scale] for x, y in points]
                store.write_text(json.dumps(corners, indent=2))
                break

    print(f"{len(corners)} images annotated -> {store}")


if __name__ == "__main__":
    main()
