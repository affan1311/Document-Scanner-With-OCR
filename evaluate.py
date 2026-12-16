"""Benchmark both detectors (IoU, FPS) and both OCR engines (CER, WER, speed).

Dataset layout:
    <dataset>/images/<name>.jpg
    <dataset>/corners.json        {"<name>.jpg": [[x, y] * 4]}   (annotate.py)
    <dataset>/text/<name>.txt     exact text printed on the page
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scanner.detect import DETECTORS
from scanner.metrics import cer, quad_iou, wer
from scanner.ocr import ENGINES
from scanner.process import enhance, four_point_transform


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bar_chart(path, summary, key, title):
    plt.figure(figsize=(4, 3))
    bars = plt.bar(list(summary), [s[key] for s in summary.values()])
    plt.bar_label(bars, fmt="%.3f")
    plt.title(title)
    plt.margins(y=0.15)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="dataset")
    parser.add_argument("--out", default="results")
    parser.add_argument("--mode", default="grey", choices=["binary", "grey", "colour"])
    args = parser.parse_args()
    root, out = Path(args.dataset), Path(args.out)
    out.mkdir(exist_ok=True)
    truth = json.loads((root / "corners.json").read_text())

    # Load the OCR models before timing so start-up cost is not measured.
    available = {}
    for name, engine in ENGINES.items():
        try:
            engine(cv2.imread(str(root / "images" / next(iter(truth)))))
            available[name] = engine
        except Exception as error:
            print(f"Skipping {name}: {error}")

    detection, recognition = [], []
    for filename, corners in truth.items():
        image = cv2.imread(str(root / "images" / filename))
        if image is None:
            print(f"Missing image: {filename}")
            continue
        for name, detector in DETECTORS.items():
            start = time.perf_counter()
            found = detector(image)
            seconds = time.perf_counter() - start
            detection.append({"image": filename, "method": name,
                              "iou": quad_iou(found, corners), "seconds": seconds})

        text_file = root / "text" / (Path(filename).stem + ".txt")
        if not text_file.exists():
            continue
        reference = text_file.read_text(encoding="utf-8")
        # OCR uses the true corners, so engines are compared independently of detection.
        page = enhance(four_point_transform(image, corners), args.mode)
        for name, engine in available.items():
            start = time.perf_counter()
            text = engine(page)
            seconds = time.perf_counter() - start
            recognition.append({"image": filename, "engine": name,
                                "cer": cer(reference, text), "wer": wer(reference, text),
                                "seconds": seconds})
        print(f"done {filename}")

    lines = [f"# Results ({len(truth)} images, enhancement: {args.mode})", "",
             "| Detector | Mean IoU | Success (IoU>0.9) | FPS |", "|---|---|---|---|"]
    detectors = {}
    for name in DETECTORS:
        rows = [r for r in detection if r["method"] == name]
        detectors[name] = {"iou": mean(rows, "iou"), "fps": 1 / mean(rows, "seconds")}
        success = sum(r["iou"] > 0.9 for r in rows) / len(rows)
        lines.append(f"| {name} | {detectors[name]['iou']:.3f} | {success:.0%} "
                     f"| {detectors[name]['fps']:.1f} |")
    write_csv(out / "detection.csv", detection)
    bar_chart(out / "iou.png", detectors, "iou", "Mean IoU")
    bar_chart(out / "detection_fps.png", detectors, "fps", "Detection FPS")

    if recognition:
        lines += ["", "| OCR engine | Mean CER | Mean WER | Seconds/page |", "|---|---|---|---|"]
        engines = {}
        for name in available:
            rows = [r for r in recognition if r["engine"] == name]
            engines[name] = {"cer": mean(rows, "cer"), "wer": mean(rows, "wer")}
            lines.append(f"| {name} | {engines[name]['cer']:.3f} | {engines[name]['wer']:.3f} "
                         f"| {mean(rows, 'seconds'):.2f} |")
        write_csv(out / "ocr.csv", recognition)
        bar_chart(out / "cer.png", engines, "cer", "Mean CER (lower is better)")

    summary = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
