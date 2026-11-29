"""FastAPI backend untuk klasifikasi citra MRI tumor otak + Grad-CAM."""

import base64
import io
from pathlib import Path
from typing import Dict

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from src.config import BEST_MODEL_PATH
from src.dataset import IMAGE_EXTENSIONS, get_transforms
from src.gradcam import compute_gradcam, get_target_layer, overlay_heatmap
from src.predict import get_cached_model, predict_pil_image, validate_mri_image

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/tiff",
}
DISCLAIMER = "Bukan pengganti diagnosis medis"

app = FastAPI(
    title="Brain Tumor MRI Classifier API",
    description="API klasifikasi citra MRI otak (glioma, meningioma, pituitary, notumor).",
    version="1.0.0",
)


async def _read_and_validate_image(file: UploadFile) -> Image.Image:
    """Memvalidasi tipe, ukuran, dan integritas gambar yang diupload."""
    suffix = Path(file.filename or "").suffix.lower()
    content_type = (file.content_type or "").lower()

    if suffix not in IMAGE_EXTENSIONS and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Tipe file tidak valid. Unggah gambar JPG, PNG, BMP, atau TIFF.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File upload kosong.")
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail="Ukuran file melebihi batas maksimal 10 MB.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB")
        validate_mri_image(rgb_img)
        return rgb_img
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"File bukan gambar yang valid atau korup: {exc}",
        ) from exc


@app.get("/health")
def health_check() -> Dict:
    """Endpoint pengecekan status layanan dan kesiapan model."""
    return {
        "status": "ok",
        "model_exists": BEST_MODEL_PATH.exists(),
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)) -> Dict:
    """Memprediksi kelas tumor otak dari gambar MRI yang diunggah."""
    image = await _read_and_validate_image(file)
    result = predict_pil_image(image)
    return {
        **result,
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict/explain")
async def predict_explain_endpoint(file: UploadFile = File(...)) -> Dict:
    """Memprediksi kelas tumor otak sekaligus mengembalikan heatmap Grad-CAM (base64)."""
    image = await _read_and_validate_image(file)
    model, class_names, device = get_cached_model()
    _, eval_transform = get_transforms()

    # Tentukan nama arsitektur untuk layer Grad-CAM
    model_name = "efficientnet_b0" if hasattr(model, "features") else "resnet50"
    target_layer = get_target_layer(model, model_name)

    tensor = eval_transform(image).unsqueeze(0).to(device)
    cam, pred_idx, _ = compute_gradcam(model, tensor, target_layer)
    overlay = overlay_heatmap(image, cam)

    # Encode overlay ke PNG base64
    buf = io.BytesIO()
    overlay.save(buf, format="PNG")
    gradcam_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    result = predict_pil_image(image)
    return {
        **result,
        "gradcam_base64": gradcam_b64,
        "disclaimer": DISCLAIMER,
    }
