"""Evaluasi model terbaik pada test set dan simpan laporan ke reports/."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from tqdm import tqdm

from src.config import BEST_MODEL_PATH, CLASS_NAMES, NUM_CLASSES, REPORTS_DIR
from src.dataset import get_dataloaders
from src.model import build_model


def load_trained_model(
    checkpoint_path: Path, device: torch.device
) -> Tuple[torch.nn.Module, List[str]]:
    """Memuat model terbaik dari checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan di {checkpoint_path}. Jalankan training terlebih dahulu."
        )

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
    return model, class_names


def plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], save_path: Path
) -> None:
    """Menyimpan gambar confusion matrix."""
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title("Confusion Matrix (Test Set)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    save_path: Path,
) -> Dict[str, float]:
    """Membuat kurva ROC one-vs-rest per kelas dan mengembalikan nilai AUC."""
    roc_auc_per_class: Dict[str, float] = {}
    fig, ax = plt.subplots(figsize=(7.5, 6))

    for i, cls_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        cls_auc = float(auc(fpr, tpr))
        roc_auc_per_class[cls_name] = cls_auc
        ax.plot(fpr, tpr, lw=2, label=f"{cls_name} (AUC = {cls_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.5000)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (One-vs-Rest) - Test Set")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

    return roc_auc_per_class


def evaluate(checkpoint_path: Path = BEST_MODEL_PATH) -> Dict:
    """Menjalankan evaluasi lengkap pada test set dan menyimpan hasil ke reports/."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluasi menggunakan device: {device}")

    model, class_names = load_trained_model(checkpoint_path, device)
    _, _, test_loader, _ = get_dataloaders(num_workers=0)

    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluasi [Test]"):
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_labels.extend(labels.numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.append(probs)

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.vstack(all_probs)

    acc = float(accuracy_score(y_true, y_pred))
    report_text = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    print(f"\nTest Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(report_text)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    plot_confusion_matrix(cm, class_names, cm_path)

    # ROC-AUC (One-vs-Rest)
    y_true_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    roc_path = REPORTS_DIR / "roc_curve.png"
    roc_auc_per_class = plot_roc_curves(y_true_bin, y_prob, class_names, roc_path)
    macro_roc_auc = float(
        roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr")
    )

    # Daftar sampel salah prediksi
    test_samples = test_loader.dataset.samples
    misclassified_rows = []
    for idx, (true_idx, pred_idx) in enumerate(zip(y_true, y_pred)):
        if true_idx != pred_idx:
            img_path, _ = test_samples[idx]
            row = {
                "path": str(img_path),
                "true_label": class_names[true_idx],
                "predicted_label": class_names[pred_idx],
                "confidence": float(y_prob[idx, pred_idx]),
            }
            for cls_i, cls_name in enumerate(class_names):
                row[f"prob_{cls_name}"] = float(y_prob[idx, cls_i])
            misclassified_rows.append(row)

    misclassified_df = pd.DataFrame(misclassified_rows)
    misclassified_path = REPORTS_DIR / "misclassified.csv"
    misclassified_df.to_csv(misclassified_path, index=False)

    # Simpan metrik ke JSON
    metrics_payload = {
        "test_accuracy": acc,
        "macro_roc_auc_ovr": macro_roc_auc,
        "roc_auc_per_class": roc_auc_per_class,
        "total_test_samples": int(len(y_true)),
        "total_misclassified": int(len(misclassified_rows)),
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
    }
    metrics_path = REPORTS_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Metrik disimpan di: {metrics_path}")
    print(f"Confusion matrix disimpan di: {cm_path}")
    print(f"Kurva ROC disimpan di: {roc_path}")
    print(f"Daftar salah prediksi ({len(misclassified_rows)} sampel) disimpan di: {misclassified_path}")

    return metrics_payload


if __name__ == "__main__":
    evaluate()
