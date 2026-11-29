"""Script inference untuk memprediksi satu citra MRI tumor otak."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from src.config import BEST_MODEL_PATH
from src.dataset import IMAGE_EXTENSIONS, get_transforms
from src.evaluate import load_trained_model

# Cache agar model hanya di-load sekali
_MODEL_CACHE: Dict[Tuple[str, str], Tuple[torch.nn.Module, List[str], torch.device]] = {}


def get_cached_model(
    checkpoint_path: Path = BEST_MODEL_PATH,
) -> Tuple[torch.nn.Module, List[str], torch.device]:
    """Memuat model sekali dan menyimpannya di cache (mendukung CPU/GPU)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_key = (str(checkpoint_path.resolve()), str(device))

    if cache_key not in _MODEL_CACHE:
        model, class_names = load_trained_model(checkpoint_path, device)
        _MODEL_CACHE[cache_key] = (model, class_names, device)

    return _MODEL_CACHE[cache_key]


def validate_mri_image(image: Image.Image) -> None:
    """Memvalidasi apakah citra layak diproses sebagai MRI (bukan gambar berwarna/polos)."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if w < 64 or h < 64:
        raise ValueError(
            f"Resolusi gambar terlalu kecil ({w}x{h} px). Minimal 64x64 px."
        )

    arr = np.asarray(rgb, dtype=np.float32)
    if float(arr.std()) < 5.0:
        raise ValueError("Gambar tampak polos/kosong dan bukan citra MRI yang valid.")

    # Citra MRI otak bersifat grayscale/monokrom (selisih antar channel RGB sangat kecil)
    channel_diff = np.maximum(
        np.abs(arr[:, :, 0] - arr[:, :, 1]),
        np.abs(arr[:, :, 1] - arr[:, :, 2]),
    )
    if float(channel_diff.mean()) > 10.0 or float(np.percentile(channel_diff, 95)) > 30.0:
        raise ValueError(
            "Gambar terdeteksi sebagai citra berwarna (bukan citra MRI grayscale). "
            "Silakan unggah citra MRI otak yang valid."
        )

    # Citra MRI otak berlatar gelap, bukan foto/dokumen berlatar putih
    gray = arr.mean(axis=2)
    h, w = gray.shape
    b = max(4, min(h, w) // 20)
    border = np.concatenate([
        gray[:b, :].ravel(),
        gray[-b:, :].ravel(),
        gray[:, :b].ravel(),
        gray[:, -b:].ravel(),
    ])
    white_ratio = float((gray >= 235.0).mean())
    if white_ratio > 0.30 or float(np.median(border)) > 180.0:
        raise ValueError(
            "Gambar memiliki latar belakang putih/terlalu terang dan tidak sesuai karakteristik citra MRI otak."
        )


def validate_and_load_image(path: str | Path) -> Image.Image:
    """Memvalidasi keberadaan, format ekstensi, dan integritas file gambar."""
    img_path = Path(path)
    if not img_path.exists() or not img_path.is_file():
        raise FileNotFoundError(f"File tidak ditemukan: {img_path}")

    if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(
            f"Format file '{img_path.suffix}' tidak didukung. "
            f"Gunakan salah satu: {sorted(IMAGE_EXTENSIONS)}"
        )

    try:
        with Image.open(img_path) as img:
            img.verify()
        with Image.open(img_path) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"File gambar korup atau tidak valid ({img_path}): {exc}") from exc


def predict_pil_image(
    image: Image.Image,
    checkpoint_path: Path = BEST_MODEL_PATH,
) -> Dict:
    """Memprediksi citra PIL RGB dan mengembalikan label, confidence, dan probabilitas."""
    model, class_names, device = get_cached_model(checkpoint_path)
    _, eval_transform = get_transforms()

    tensor = eval_transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1)[0].cpu().tolist()

    pred_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    probabilities = {cls: float(probs[i]) for i, cls in enumerate(class_names)}

    return {
        "label": class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": probabilities,
    }


def predict_image(
    path: str | Path,
    checkpoint_path: Path = BEST_MODEL_PATH,
) -> Dict:
    """Memvalidasi file gambar lalu menjalankan prediksi kelas tumor otak."""
    image = validate_and_load_image(path)
    validate_mri_image(image)
    return predict_pil_image(image, checkpoint_path=checkpoint_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prediksi satu citra MRI tumor otak.")
    parser.add_argument("image_path", type=str, help="Path ke file gambar MRI.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=BEST_MODEL_PATH,
        help="Path ke checkpoint model (.pth).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = predict_image(args.image_path, checkpoint_path=args.checkpoint)
    print(json.dumps(result, indent=2))
