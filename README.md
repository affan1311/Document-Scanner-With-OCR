# Document Scanner with OCR

Offline scanner for printed English documents: page detection, 4-point perspective
correction, shadow removal and OCR, from a photo or a live webcam.

## Setup (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
winget install --id UB-Mannheim.TesseractOCR -e
```

EasyOCR downloads its model weights on first use; after that everything runs offline.

## Usage

| Task | Command |
|---|---|
| Web UI (Gradio) | `python app.py` |
| Web UI (Streamlit) | `streamlit run streamlit_app.py` |
| Live webcam window | `python webcam.py` |
| Mark ground-truth corners | `python annotate.py dataset` |
| Benchmark | `python evaluate.py dataset` |
| Synthetic smoke test | `python make_synthetic.py` then `python evaluate.py sample_data --out results_synthetic` |

## Pipeline

1. **Detection**, two methods: Canny edges + contours, and Otsu thresholding +
   morphology + contours.
2. **Rectification**: 4-point perspective transform.
3. **Enhancement**: illumination division for shadow removal, optional adaptive
   thresholding.
4. **OCR**: Tesseract or EasyOCR.

## Collecting the dataset

- Put 30 or more photos in `dataset/images/`, varying lighting, background and angle.
- Put the exact page text in `dataset/text/<same name>.txt`.
- Run `annotate.py`, clicking the four corners of each page.

## Limitations

- All four corners must be visible and the page must be roughly flat.
- A page on a background of similar brightness is likely to be missed.
- Cursive handwriting and crumpled pages are out of scope.
- Multi-column layouts may be read in the wrong order.

## Privacy

Processing is local and the UI listens only on this computer. Scans are saved
unencrypted in `output/` (and the web UI keeps temporary copies), so delete them
after handling sensitive documents. Do not commit real documents to GitHub.
