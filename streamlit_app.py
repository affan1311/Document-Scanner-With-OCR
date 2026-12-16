"""Streamlit UI. Run with: streamlit run streamlit_app.py"""
import cv2
import numpy as np
import streamlit as st

from scanner.detect import DETECTORS
from scanner.pipeline import scan
from scanner.process import MODES

st.set_page_config(page_title="Document Scanner", layout="wide")
st.title("Document Scanner with OCR")

with st.sidebar:
    detector = st.radio("Detection", list(DETECTORS))
    mode = st.radio("Enhancement", list(MODES), index=list(MODES).index("grey"))
    engine = st.radio("OCR", ["tesseract", "easyocr", "none"])
    source = st.radio("Input", ["Upload", "Camera"])

if source == "Upload":
    file = st.file_uploader("Document photo", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo of the document")

if file is None:
    st.info("Upload or capture a document to scan it.")
    st.stop()

image = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
if image is None:
    st.error("This file could not be read as an image.")
    st.stop()

try:
    with st.spinner("Scanning..."):
        result = scan(image, detector, mode, None if engine == "none" else engine)
except Exception as error:  # e.g. Tesseract not installed
    st.error(f"Scan failed: {error}")
    st.stop()

if result.corners is None:
    st.warning("No page boundary found; the whole image was processed.")

left, right = st.columns(2)
left.image(result.overlay, channels="BGR", caption="Detected page")
# Grey and binary scans have one channel; st.image accepts "BGR" only for three.
channels = "BGR" if result.scan.ndim == 3 else "RGB"
right.image(result.scan, channels=channels, caption="Scan", output_format="PNG")

png = cv2.imencode(".png", result.scan)[1].tobytes()
right.download_button("Download scan (.png)", png, "scan.png", "image/png")

if engine != "none":
    st.text_area("Extracted text", result.text, height=300)
    st.download_button("Download text (.txt)", result.text, "scan.txt", "text/plain")
