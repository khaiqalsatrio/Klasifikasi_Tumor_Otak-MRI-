"""Grad-CAM untuk visualisasi area fokus model pada citra MRI."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from src.config import BEST_MODEL_PATH, CLASS_NAMES, NUM_CLASSES, REPORTS_DIR, TEST_DIR
from src.dataset import _collect_samples, get_transforms
from src.model import build_model


def get_target_layer(
    model: torch.nn.Module, model_name: str, layer_name: str = "layer4"
) -> torch.nn.Module:
    """Mengambil layer konvolusi backbone untuk Grad-CAM (layer4 atau layer3 pada ResNet50)."""
    arch = model_name.lower().strip()
    if arch == "resnet50":
        if layer_name == "layer3":
            return model.layer3[-1]
        return model.layer4[-1]
    if arch == "efficientnet_b0":
        if layer_name == "layer3":
            return model.features[-2]
        return model.features[-1]
    raise ValueError(f"Target layer Grad-CAM belum didefinisikan untuk '{model_name}'.")


def compute_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_layer: torch.nn.Module,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """Menghitung peta Grad-CAM (nilai [0, 1]) untuk satu tensor input (1, 3, H, W)."""
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def forward_hook(_module, _inp, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad()
        outputs = model(input_tensor)
        probs = F.softmax(outputs, dim=1)
        pred_class = int(outputs.argmax(dim=1).item())
        cls_idx = pred_class if target_class is None else target_class
        confidence = float(probs[0, pred_class].item())

        score = outputs[0, cls_idx]
        score.backward()

        act = activations[0][0]  # (C, H, W)
        grad = gradients[0][0]   # (C, H, W)
        weights = grad.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)

        cam = (weights * act).sum(dim=0)
        cam = F.relu(cam).cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    return cam, pred_class, confidence


def overlay_heatmap(
    orig_image: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> Image.Image:
    """Menggabungkan heatmap Grad-CAM di atas citra asli sesuai ukuran aslinya."""
    orig_rgb = orig_image.convert("RGB")
    orig_w, orig_h = orig_rgb.size

    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (orig_w, orig_h), resample=Image.BILINEAR
    )
    cam_norm = np.asarray(cam_img, dtype=np.float32) / 255.0

    colormap = matplotlib.colormaps[colormap_name.lower()]
    heatmap_rgb = (colormap(cam_norm)[:, :, :3] * 255).astype(np.uint8)
    orig_np = np.asarray(orig_rgb, dtype=np.float32)

    blended = ((1.0 - alpha) * orig_np + alpha * heatmap_rgb.astype(np.float32))
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def generate_gradcam_for_image(
    image_path: Path,
    model: torch.nn.Module,
    model_name: str,
    device: torch.device,
    target_class: Optional[int] = None,
) -> Tuple[Image.Image, Image.Image, int, float]:
    """Menghasilkan citra asli dan overlay Grad-CAM untuk satu path gambar."""
    _, eval_transform = get_transforms()
    with Image.open(image_path) as img:
        orig_image = img.convert("RGB")

    input_tensor = eval_transform(orig_image).unsqueeze(0).to(device)
    target_layer = get_target_layer(model, model_name)
    cam, pred_class, confidence = compute_gradcam(
        model, input_tensor, target_layer, target_class=target_class
    )
    overlay = overlay_heatmap(orig_image, cam)
    return orig_image, overlay, pred_class, confidence


def _save_comparison(
    orig: Image.Image,
    overlay: Image.Image,
    true_label: str,
    pred_label: str,
    confidence: float,
    save_path: Path,
) -> None:
    """Menyimpan gambar perbandingan (Asli vs Grad-CAM)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(orig)
    axes[0].set_title(f"Original (True: {true_label})")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title(f"Grad-CAM (Pred: {pred_label}, {confidence:.2%})")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def generate_gradcam_report(
    checkpoint_path: Path = BEST_MODEL_PATH,
    output_dir: Path = REPORTS_DIR / "gradcam",
    samples_per_group: int = 3,
) -> Dict[str, int]:
    """Menyimpan maksimal 3 contoh benar dan 3 contoh salah per kelas ke reports/gradcam/."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan di {checkpoint_path}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = checkpoint.get("model_name", "resnet50")
    num_classes = checkpoint.get("num_classes", NUM_CLASSES)
    class_names = checkpoint.get("class_names", CLASS_NAMES)

    model = build_model(
        name=model_name,
        num_classes=num_classes,
        freeze_backbone=False,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # 1. Contoh salah prediksi dari misclassified.csv
    misclassified_csv = REPORTS_DIR / "misclassified.csv"
    misclassified_paths: set[str] = set()
    wrong_saved = 0

    if misclassified_csv.exists():
        mis_df = pd.read_csv(misclassified_csv)
        misclassified_paths = set(mis_df["path"].astype(str).tolist())
        for cls_name in class_names:
            cls_rows = mis_df[mis_df["true_label"] == cls_name].head(samples_per_group)
            for idx, (_, row) in enumerate(cls_rows.iterrows(), start=1):
                img_path = Path(row["path"])
                orig, overlay, pred_idx, conf = generate_gradcam_for_image(
                    img_path, model, model_name, device
                )
                save_path = output_dir / "misclassified" / cls_name / f"{idx}_{img_path.stem}.png"
                _save_comparison(
                    orig, overlay, cls_name, class_names[pred_idx], conf, save_path
                )
                wrong_saved += 1

    # 2. Contoh benar per kelas dari test set
    test_samples = _collect_samples(TEST_DIR, class_names=class_names, deduplicate=False)
    correct_counts = {cls_name: 0 for cls_name in class_names}
    correct_saved = 0

    for img_path, true_idx in test_samples:
        cls_name = class_names[true_idx]
        if correct_counts[cls_name] >= samples_per_group:
            continue
        if str(img_path) in misclassified_paths:
            continue

        orig, overlay, pred_idx, conf = generate_gradcam_for_image(
            img_path, model, model_name, device
        )
        if pred_idx == true_idx:
            correct_counts[cls_name] += 1
            save_path = (
                output_dir
                / "correct"
                / cls_name
                / f"{correct_counts[cls_name]}_{img_path.stem}.png"
            )
            _save_comparison(
                orig, overlay, cls_name, class_names[pred_idx], conf, save_path
            )
            correct_saved += 1

    print(f"Grad-CAM selesai: {correct_saved} contoh benar & {wrong_saved} contoh salah disimpan di {output_dir}")
    return {"correct": correct_saved, "misclassified": wrong_saved}


if __name__ == "__main__":
    generate_gradcam_report()
