"""Definisi arsitektur model transfer learning (ResNet50 & EfficientNet-B0)."""

from typing import Tuple

import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights

from src.config import MODEL_NAME, NUM_CLASSES


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Mengembalikan jumlah (total_params, trainable_params)."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def print_parameter_summary(model: nn.Module, prefix: str = "Model") -> None:
    """Menampilkan ringkasan jumlah parameter total dan trainable."""
    total, trainable = count_parameters(model)
    pct = (trainable / total * 100) if total > 0 else 0.0
    print(f"[{prefix}] Total params: {total:,} | Trainable params: {trainable:,} ({pct:.2f}%)")


def build_model(
    name: str = MODEL_NAME,
    num_classes: int = NUM_CLASSES,
    freeze_backbone: bool = True,
    pretrained: bool = True,
) -> nn.Module:
    """Membangun model pretrained dan mengganti layer klasifikasi akhir."""
    arch = name.lower().strip()

    if arch == "resnet50":
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif arch == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(
            f"Arsitektur '{name}' tidak didukung. Pilih 'resnet50' atau 'efficientnet_b0'."
        )

    print_parameter_summary(model, prefix=f"{arch} (freeze={freeze_backbone})")
    return model


def unfreeze_backbone(model: nn.Module) -> nn.Module:
    """Membuka seluruh parameter backbone agar ikut dilatih pada fine-tuning tahap 2."""
    for param in model.parameters():
        param.requires_grad = True
    print_parameter_summary(model, prefix="Unfrozen")
    return model
