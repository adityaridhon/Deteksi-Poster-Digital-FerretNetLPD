"""FastAPI entry point for the FerretNet-LPD poster detector POC."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from .inference import ALLOWED_TYPES, MAX_BYTES, decode_image, predict
from .model import load_model

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
WEIGHTS_PATH = next(
    (p for p in (WEIGHTS_DIR / "best_ferretnet.pth", WEIGHTS_DIR / "best_ferretnet.pth") if p.exists()),
    WEIGHTS_DIR / "best_ferretnet.pth",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model(str(WEIGHTS_PATH))
    yield
    app.state.model = None


app = FastAPI(title="FerretNet-LPD Poster Detector", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    model = getattr(app.state, "model", None)
    device = str(next(model.parameters()).device) if model is not None else None
    return {"status": "ok", "model_loaded": model is not None, "device": device}


@app.post("/api/predict")
async def predict_endpoint(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Only JPEG and PNG images are supported.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit.")
    try:
        image = decode_image(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result = await run_in_threadpool(predict, app.state.model, image)
    return {"status": "success", "filename": file.filename or "input.png", **result}
