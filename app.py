"""Gradio UI: scan an uploaded photo or webcam snapshot, or preview live detection."""
import tempfile

import cv2
import gradio as gr

from scanner.detect import DETECTORS
from scanner.pipeline import draw_outline, scan
from scanner.process import MODES


def run_scan(image, detector, mode, engine):
    if image is None:
        raise gr.Error("Please upload or capture an image first.")
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    try:
        result = scan(bgr, detector, mode, None if engine == "none" else engine)
    except Exception as error:  # e.g. Tesseract not installed
        raise gr.Error(f"Scan failed: {error}")
    if result.corners is None:
        gr.Warning("No page boundary found; the whole image was processed.")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(result.text)
    scanned = result.scan
    if scanned.ndim == 3:
        scanned = cv2.cvtColor(scanned, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(result.overlay, cv2.COLOR_BGR2RGB), scanned, result.text, f.name


def live_outline(frame, detector):
    if frame is None:
        return None
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(draw_outline(bgr, DETECTORS[detector](bgr)), cv2.COLOR_BGR2RGB)


with gr.Blocks(title="Document Scanner with OCR") as demo:
    gr.Markdown("# Document Scanner with OCR")
    with gr.Tab("Scan"):
        with gr.Row():
            source = gr.Image(label="Photo", sources=["upload", "webcam"], type="numpy")
            overlay = gr.Image(label="Detected page")
            scanned = gr.Image(label="Scan", format="png")
        with gr.Row():
            detector = gr.Radio(list(DETECTORS), value="canny", label="Detection")
            mode = gr.Radio(list(MODES), value="grey", label="Enhancement")
            engine = gr.Radio(["tesseract", "easyocr", "none"], value="tesseract", label="OCR")
        button = gr.Button("Scan", variant="primary")
        text = gr.Textbox(label="Extracted text", lines=12)
        download = gr.File(label="Download .txt")
        button.click(run_scan, [source, detector, mode, engine],
                     [overlay, scanned, text, download])
    with gr.Tab("Live webcam"):
        live_detector = gr.Radio(list(DETECTORS), value="canny", label="Detection")
        with gr.Row():
            camera = gr.Image(label="Camera", sources=["webcam"], streaming=True, type="numpy")
            preview = gr.Image(label="Live detection")
        camera.stream(live_outline, [camera, live_detector], preview, stream_every=0.1)


if __name__ == "__main__":
    demo.launch()  # local only; documents never leave this computer
