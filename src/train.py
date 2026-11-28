"""Script training 2 tahap (freeze -> unfreeze) dengan early stopping."""

import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CLASS_NAMES,
    EARLY_STOPPING_PATIENCE,
    EPOCHS_STAGE1,
    EPOCHS_STAGE2,
    FINE_TUNE_LR,
    LEARNING_RATE,
    MODEL_NAME,
    MODELS_DIR,
    NUM_CLASSES,
    REPORTS_DIR,
    SEED,
)
from src.dataset import get_dataloaders
from src.model import build_model, unfreeze_backbone


def set_seed(seed: int = SEED) -> None:
    """Mengatur random seed agar hasil training reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[optim.Optimizer] = None,
    desc: str = "",
) -> Tuple[float, float]:
    """Menjalankan 1 epoch untuk training (jika optimizer ada) atau validasi."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total_samples = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(device)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total_samples += batch_size

    avg_loss = total_loss / total_samples
    accuracy = correct / total_samples
    return avg_loss, accuracy


def plot_training_curves(history_df: pd.DataFrame, save_path: Path) -> None:
    """Membuat dan menyimpan plot kurva loss serta accuracy."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    epochs = history_df["epoch"]

    # Kurva Loss
    axes[0].plot(epochs, history_df["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history_df["val_loss"], label="Val Loss", marker="o", markersize=3)
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Kurva Accuracy
    axes[1].plot(epochs, history_df["train_acc"], label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs, history_df["val_acc"], label="Val Acc", marker="o", markersize=3)
    axes[1].set_title("Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def train(
    model_name: str = MODEL_NAME,
    epochs_stage1: int = EPOCHS_STAGE1,
    epochs_stage2: int = EPOCHS_STAGE2,
    batch_size: int = BATCH_SIZE,
    lr_stage1: float = LEARNING_RATE,
    lr_stage2: float = FINE_TUNE_LR,
    patience: int = EARLY_STOPPING_PATIENCE,
    seed: int = SEED,
) -> pd.DataFrame:
    """Menjalankan training 2 tahap, menyimpan best_model.pth, history.csv, dan kurva."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Menggunakan device: {device}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _, class_weights = get_dataloaders(
        batch_size=batch_size, seed=seed
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    model = build_model(model_name, num_classes=NUM_CLASSES, freeze_backbone=True).to(device)

    history: List[Dict[str, float | int]] = []
    best_val_loss = float("inf")
    global_epoch = 0

    def save_if_best(val_loss: float, val_acc: float) -> bool:
        nonlocal best_val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_name": model_name,
                    "num_classes": NUM_CLASSES,
                    "class_names": CLASS_NAMES,
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_val_acc": val_acc,
                },
                BEST_MODEL_PATH,
            )
            return True
        return False

    # --- Tahap 1: Freeze backbone ---
    print(f"\n=== Tahap 1: Freeze Backbone ({epochs_stage1} epoch, lr={lr_stage1}) ===")
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr_stage1
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    for _ in range(epochs_stage1):
        global_epoch += 1
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer, desc=f"Epoch {global_epoch} [Train]"
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device, desc=f"Epoch {global_epoch} [Val]"
        )
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        is_best = save_if_best(val_loss, val_acc)
        mark = " *" if is_best else ""
        print(
            f"Epoch {global_epoch:02d} [S1] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {current_lr:.2e}{mark}"
        )
        history.append({
            "epoch": global_epoch,
            "stage": 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": current_lr,
        })

    # --- Tahap 2: Unfreeze backbone (fine-tuning) ---
    print(f"\n=== Tahap 2: Fine-Tuning ({epochs_stage2} epoch, lr={lr_stage2}) ===")
    unfreeze_backbone(model)
    optimizer = optim.Adam(model.parameters(), lr=lr_stage2)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    no_improve_epochs = 0

    for _ in range(epochs_stage2):
        global_epoch += 1
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer, desc=f"Epoch {global_epoch} [Train]"
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device, desc=f"Epoch {global_epoch} [Val]"
        )
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        is_best = save_if_best(val_loss, val_acc)
        if is_best:
            no_improve_epochs = 0
            mark = " *"
        else:
            no_improve_epochs += 1
            mark = ""

        print(
            f"Epoch {global_epoch:02d} [S2] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {current_lr:.2e}{mark}"
        )
        history.append({
            "epoch": global_epoch,
            "stage": 2,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "lr": current_lr,
        })

        if no_improve_epochs >= patience:
            print(f"Early stopping aktif setelah {patience} epoch tanpa perbaikan val_loss.")
            break

    history_df = pd.DataFrame(history)
    history_path = REPORTS_DIR / "history.csv"
    history_df.to_csv(history_path, index=False)

    curves_path = REPORTS_DIR / "training_curves.png"
    plot_training_curves(history_df, curves_path)

    print(f"\nTraining selesai. Model terbaik: {BEST_MODEL_PATH}")
    print(f"History disimpan di: {history_path}")
    print(f"Plot kurva disimpan di: {curves_path}")
    return history_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Training model klasifikasi tumor otak.")
    parser.add_argument("--model", type=str, default=MODEL_NAME, choices=["resnet50", "efficientnet_b0"])
    parser.add_argument("--epochs-stage1", type=int, default=EPOCHS_STAGE1)
    parser.add_argument("--epochs-stage2", type=int, default=EPOCHS_STAGE2)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr1", type=float, default=LEARNING_RATE)
    parser.add_argument("--lr2", type=float, default=FINE_TUNE_LR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        model_name=args.model,
        epochs_stage1=args.epochs_stage1,
        epochs_stage2=args.epochs_stage2,
        batch_size=args.batch_size,
        lr_stage1=args.lr1,
        lr_stage2=args.lr2,
    )
