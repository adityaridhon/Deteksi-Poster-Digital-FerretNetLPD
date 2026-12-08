# Project Specification: FerretNet-LPD Poster Detector (POC)

## 1. Overview & Architecture
Build a full-stack Proof-of-Concept (POC) web application for detecting AI-generated digital posters using **FerretNet** with **Local Pixel Dependencies (LPD)** and **Grad-CAM** visual explanations.

- **Architecture:** Monorepo (`backend/` + `frontend/`), decoupled client-server via REST API (`multipart/form-data` request $\rightarrow$ JSON response with Base64 Grad-CAM image).
- **Key Domain Constraint (CRITICAL):** **NO RESIZING / INTERPOLATION** is allowed on the poster image before cropping. The model relies on forensic local pixel artifacts ($3 \times 3$ median reconstruction discrepancy). The user must interactively pan/drag a fixed **$256 \times 256$ pixel** selection box over the original 1:1 resolution image on the frontend, crop that exact $256 \times 256$ patch, and send only that patch to the backend.

---

## 2. Directory Structure
Ensure the project adheres to this structure:

```text
ferretnet-poc/
├── backend/
│   ├── weights/
│   │   └── best.pth                # Pre-loaded PyTorch checkpoint (user-provided)
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                 # FastAPI app, CORS, Lifespan, /api/predict
│   │   ├── model.py                # FerretNet architecture & safe .pth loader
│   │   └── inference.py            # Preprocessing, forward pass, Grad-CAM + Base64
│   └── requirements.txt
└── frontend/
    ├── src/
    │   ├── components/
    │   │   ├── InteractiveCropper.vue  # 1:1 256x256 draggable crop window on poster
    │   │   └── ResultPanel.vue         # Label, confidence bar, & Grad-CAM display
    │   ├── services/
    │   │   └── api.ts                  # Typed fetch/axios client for /api/predict
    │   ├── types/
    │   │   └── prediction.ts           # TypeScript interfaces matching FastAPI JSON
    │   ├── App.vue                     # Main 2-column layout & state orchestration
    │   └── main.ts
    └── package.json
```

---

## 3. Backend Specification (FastAPI + PyTorch CPU)

### 3.1 Tech Stack & Environment
- Python 3.11+, FastAPI, Uvicorn, PyTorch (CPU), Pillow, NumPy, OpenCV (`opencv-python-headless`), `python-multipart`.
- CORS enabled for `http://localhost:5173`.

### 3.2 Model Loading (`app/model.py` & `lifespan`)
- Load `weights/best.pth` once during FastAPI `lifespan` startup using `map_location=torch.device("cpu")` and `weights_only=False`.
- Handle checkpoint dictionary wrappers safely (`checkpoint["model_state_dict"]`, `checkpoint["state_dict"]`, `checkpoint["model"]`, or raw `state_dict`) and strip `"module."` key prefixes if present.
- Set `model.eval()`.
- *(Note for OpenCode: Create a clean placeholder/stub `FerretNet` class in `app/model.py` with a clear `# TODO: Paste exact FerretNet + LPD layer definition from Colab here` block so the server runs immediately even before the user pastes their custom class).*

### 3.3 Preprocessing & Inference Pipeline (`app/inference.py`)
1. **Input Validation:** Accept `file: UploadFile` (`image/jpeg` or `image/png`, max 5 MB). Read bytes via PIL `Image.open(...).convert("RGB")`.
2. **Dimension Guard:** If input is not $256 \times 256$, perform a deterministic `CenterCrop(256)` without resizing.
3. **Tensor Normalization:** Convert to float tensor in $[0, 1]$ (`[1, 3, 256, 256]`) and normalize per channel using official CLIP/FerretNet stats:
   - `mean = [0.48145466, 0.45782750, 0.40821073]`
   - `std  = [0.26862954, 0.26130258, 0.27577711]`
4. **Prediction:**
   - Forward pass $\rightarrow$ `logit` $\rightarrow$ `prob_fake = torch.sigmoid(logit).item()`, `prob_real = 1.0 - prob_fake`.
   - Threshold `0.5`: `label_id = 1` (`"AI-Generated (Fake)"`) if `prob_fake > 0.5` else `label_id = 0` (`"Original (Real)"`).
   - `confidence = prob_fake if label_id == 1 else prob_real`.
5. **Grad-CAM Generation:**
   - Hook activations and gradients on the last convolutional layer of `FerretNet` (before global average pooling).
   - Compute weighted combination of feature maps, apply ReLU, normalize to $[0, 1]$, resize heatmap to $256 \times 256$, apply `cv2.COLORMAP_JET`, blend (`alpha = 0.45`) onto the original $256 \times 256$ RGB crop, and encode as PNG Data URL (`data:image/png;base64,...`).

### 3.4 API Contract (`POST /api/predict`)
- **Request:** `multipart/form-data` with field `file` (PNG/JPG $256 \times 256$ crop).
- **Response (`200 OK`):**
```json
{
  "status": "success",
  "filename": "crop_256x256.png",
  "prediction": "AI-Generated (Fake)",
  "label_id": 1,
  "confidence": 0.9854,
  "probabilities": {
    "real": 0.0146,
    "fake": 0.9854
  },
  "processing_time_ms": 145.75,
  "gradcam_image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg..."
}
```

---

## 4. Frontend Specification (Vue 3 + TypeScript + Tailwind CSS v4)

### 4.1 Layout & Visual Style
- Clean, academic/modern 2-column dashboard layout on a light slate background (`bg-slate-50`), matching a clean white card aesthetic:
  - **Header:** Centered title *"Deteksi Poster Digital Hasil AI Generatif dengan FerretNet berbasis LPD"* and subtitle *"Unggah gambar, pilih area 256×256 piksel, dan jalankan deteksi."*
  - **Left Card (`Input & Area Seleksi 256×256`):**
    1. Drag-and-drop / file picker zone supporting `.jpg`, `.jpeg`, `.png` (max 5 MB). Validate that image dimensions are at least `256 × 256` px.
    2. **Interactive 1:1 Cropper (`InteractiveCropper.vue`):**
       - Display the uploaded poster scaled smoothly to fit inside the card container (`max-h-[460px] object-contain`), while tracking the **true natural pixel dimensions** (`naturalWidth`, `naturalHeight`) and display scale ratio (`scale = displayedWidth / naturalWidth`).
       - Render an interactive, draggable selection box whose size on screen equals `256 * scale` pixels (representing an exact **$256 \times 256$ native pixel** window).
       - Allow user to drag/pan the selection box smoothly with mouse or touch events, clamped strictly within image boundaries (`[0, naturalWidth - 256]`, `[0, naturalHeight - 256]`).
       - Display live native coordinates badge (e.g., `X: 120px, Y: 340px | Crop: 256×256 px (1:1)`).
       - Include a small live **1:1 Crop Preview** thumbnail (`128×128` visual preview of the exact `256×256` region) so the user sees what the model will inspect.
    3. Primary action button: **"Deteksi Area Terpilih"** (disabled while loading or when no image is uploaded; shows spinner during request).
  - **Right Card (`Hasil Klasifikasi & Grad-CAM`):**
    - Empty state placeholder before detection runs.
    - **Visual Comparison View:** Side-by-side display of:
      1. **Input Crop ($256 \times 256$)** (the exact cropped patch sent to backend).
      2. **Visualisasi Grad-CAM** (`<img :src="result.gradcam_image" />`).
    - **Classification Badge:** High-contrast pill badge:
      - `label_id === 1`: Red/Amber badge (`Terindikasi AI (Fake)`).
      - `label_id === 0`: Emerald/Green badge (`Bukan AI (Real)`).
    - **Confidence Score & Probability Breakdown:**
      - Percentage display (e.g., `98.5%`) with animated horizontal progress bar.
      - Secondary breakdown showing `Real` vs `Fake` probabilities and `processing_time_ms`.
    - **Error Banner:** Clear alert box if file validation fails or backend API is unreachable.

### 4.2 Exact Client-Side Cropping Implementation (`InteractiveCropper.vue`)
When the user clicks **"Deteksi Area Terpilih"**:
1. Create an off-screen HTML `<canvas>` with `canvas.width = 256` and `canvas.height = 256`.
2. Draw the exact native sub-rectangle using `ctx.drawImage(imgElement, cropX, cropY, 256, 256, 0, 0, 256, 256)` (**1:1 pixel mapping, zero scaling**).
3. Export lossless via `canvas.toBlob(..., 'image/png')` so no JPEG compression artifacts are introduced before inference.
4. Append the `Blob` as `file` (`crop_256x256.png`) to `FormData` and `POST` to `http://localhost:8000/api/predict`.

---

## 5. Acceptance Criteria for OpenCode
1. Running `uvicorn app.main:app --reload --port 8000` starts cleanly, loads `weights/best.pth` on CPU, and returns valid JSON (including a valid `data:image/png;base64,...` heatmap) on `POST /api/predict`.
2. Running `npm run dev` renders the 2-column Vue 3 interface without TypeScript errors.
3. Uploading a high-res poster displays the draggable `256×256` native crop box; moving it updates the coordinates and 1:1 preview in real time.
4. Clicking **Deteksi Area Terpilih** extracts an exact lossless `256×256` PNG patch, sends it to FastAPI, and renders the input crop, Grad-CAM overlay, classification label, confidence bar, and latency in the right panel.