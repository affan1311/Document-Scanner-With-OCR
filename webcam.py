"""Live webcam scanner. Keys: s = save scan + text, d = switch detector, q = quit."""
import argparse
import time
from pathlib import Path

import cv2

from scanner.detect import DETECTORS
from scanner.ocr import ENGINES
from scanner.pipeline import draw_outline
from scanner.process import enhance, four_point_transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--engine", choices=list(ENGINES), default="tesseract")
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit("Could not open the camera.")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    detector, fps, last = "canny", 0.0, time.perf_counter()

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        corners = DETECTORS[detector](frame)
        view = draw_outline(frame, corners)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        cv2.putText(view, f"{detector}  {fps:.1f} FPS  [s]ave [d]etector [q]uit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Document Scanner", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("d"):
            detector = "threshold" if detector == "canny" else "canny"
        if key == ord("s"):
            if corners is None:
                print("No page detected; nothing saved.")
                continue
            page = enhance(four_point_transform(frame, corners), "grey")
            stem = out_dir / time.strftime("scan_%Y%m%d_%H%M%S")
            cv2.imwrite(f"{stem}.png", page)
            text = ENGINES[args.engine](page)
            Path(f"{stem}.txt").write_text(text, encoding="utf-8")
            print(f"Saved {stem}.png and {stem}.txt\n{text}")

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
