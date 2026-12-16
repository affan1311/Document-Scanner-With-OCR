"""The two OCR engines that are compared: Tesseract and EasyOCR."""
import os
import shutil
from functools import lru_cache

import cv2

WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def ocr_tesseract(image):
    import pytesseract
    if not shutil.which("tesseract") and os.path.exists(WINDOWS_TESSERACT):
        pytesseract.pytesseract.tesseract_cmd = WINDOWS_TESSERACT
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return pytesseract.image_to_string(image, lang="eng").strip()


@lru_cache(maxsize=1)
def _easyocr_reader():
    import easyocr
    import torch
    # The model weights are downloaded once on first use, then it runs offline.
    return easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)


def group_into_lines(results):
    """Join EasyOCR word boxes into reading-order lines."""
    items = []
    for box, text, _confidence in results:
        ys = [p[1] for p in box]
        items.append((sum(ys) / 4, max(ys) - min(ys), min(p[0] for p in box), text))
    lines = []
    for y, height, x, text in sorted(items):
        if lines and abs(y - lines[-1]["y"]) < 0.6 * height:
            lines[-1]["words"].append((x, text))
        else:
            lines.append({"y": y, "words": [(x, text)]})
    return "\n".join(" ".join(t for _, t in sorted(line["words"])) for line in lines)


def ocr_easyocr(image):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return group_into_lines(_easyocr_reader().readtext(image))


ENGINES = {"tesseract": ocr_tesseract, "easyocr": ocr_easyocr}
