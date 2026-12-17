"""Preprocessing, forward pass and Grad-CAM visualisation for FerretNet."""

from __future__ import annotations

import base64
import io
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
MIN_SIZE = 256
MAX_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png"}


def decode_image(data: bytes) -> Image.Image:
    """Open the upload as RGB at 1:1 native resolution (no resizing or forced crop)."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    if image.width < MIN_SIZE or image.height < MIN_SIZE:
        raise ValueError(f"Image must be at least {MIN_SIZE}x{MIN_SIZE}px "
                         f"(received {image.width}x{image.height}).")
    return image


def _to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (tensor - mean) / std


class GradCAM:
    """Grad-CAM on the last convolutional layer (before global average pooling).

    Detaches at the target layer so backward() only differentiates avg_pool -> logit,
    avoiding full-network gradient computation on CPU.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.features: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_features),
        ]

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _save_features(self, _module, _inputs, output: torch.Tensor) -> torch.Tensor:
        detached = output.detach().requires_grad_(True)
        self.features = detached
        self._handles.append(detached.register_hook(self._save_gradients))
        return detached

    def _save_gradients(self, grad: torch.Tensor) -> None:
        self.gradients = grad

    def generate(self) -> np.ndarray:
        if self.features is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture features/gradients.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.features).sum(dim=1)).squeeze(0)
        cam = cam - cam.min()
        denom = cam.max()
        if denom > 0:
            cam = cam / denom
        return cam.detach().cpu().numpy()


def _encode_jpeg_data_url(rgb: np.ndarray, quality: int = 85) -> str:
    ok, buffer = cv2.imencode(
        ".jpg",
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not ok:
        raise RuntimeError("Failed to encode Grad-CAM JPEG.")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def _build_gradcam(image: Image.Image, cam: np.ndarray, alpha: float = 0.45, max_vis_side: int = 1024) -> str:
    w, h = image.size
    scale = min(1.0, max_vis_side / max(w, h))
    vis_w, vis_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    cam_resized = cv2.resize(cam, (vis_w, vis_h), interpolation=cv2.INTER_LINEAR)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32)

    base_img = image if (vis_w, vis_h) == (w, h) else image.resize((vis_w, vis_h), Image.BILINEAR)
    base = np.asarray(base_img, dtype=np.float32)
    blended = np.uint8(np.clip((1 - alpha) * base + alpha * heatmap, 0, 255))
    return _encode_jpeg_data_url(blended, quality=85)


def predict(model: torch.nn.Module, image: Image.Image) -> dict:
    """Run an image/crop through the model and return the API payload fields."""
    started = time.perf_counter()
    device = next(model.parameters()).device
    tensor = _to_tensor(image).to(device)
    target_layer = model.feature[-1]

    model.zero_grad(set_to_none=True)
    gradcam = GradCAM(model, target_layer)
    try:
        logit = model(tensor)
        prob_fake = torch.sigmoid(logit).item()
        logit.sum().backward()
        cam = gradcam.generate()
    finally:
        gradcam.remove()
    gradcam_image = _build_gradcam(image, cam)

    prob_real = 1.0 - prob_fake
    label_id = 1 if prob_fake > 0.5 else 0
    return {
        "label_id": label_id,
        "prediction": "AI-Generated (Fake)" if label_id == 1 else "Original (Real)",
        "confidence": prob_fake if label_id == 1 else prob_real,
        "probabilities": {"real": prob_real, "fake": prob_fake},
        "processing_time_ms": round((time.perf_counter() - started) * 1000, 2),
        "input_size": {"width": image.width, "height": image.height},
        "gradcam_image": gradcam_image,
    }
