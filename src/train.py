"""
train.py
--------
Training loop with early stopping, used identically for both ablation arms
(only the DataLoader's preprocessing mode changes between runs).
"""

import os
import json
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from config import (
    DEVICE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE, MODELS_DIR, LOGS_DIR, FREEZE_BACKBONE, PLOTS_DIR,
)
from src.model import build_model


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def train_model(train_loader, val_loader, mode_name: str, num_epochs: int = NUM_EPOCHS):
    """
    Train an EfficientNet-B0 classifier and save the best checkpoint.

    Parameters
    ----------
    mode_name : str
        'raw' or 'preprocessed' -- used to name saved artifacts so both
        ablation arms don't overwrite each other.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)

    model = build_model(freeze_backbone=FREEZE_BACKBONE).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_model_path = os.path.join(MODELS_DIR, f"best_model_{mode_name}.pt")

    print(f"\n=== Training run: mode='{mode_name}' | device={DEVICE} ===")
    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = validate(model, val_loader, criterion)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{num_epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping triggered after epoch {epoch}.")
                break

    elapsed = time.time() - start_time
    print(f"Training finished in {elapsed/60:.1f} min. Best model saved to {best_model_path}")

    history_path = os.path.join(LOGS_DIR, f"history_{mode_name}.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    plot_training_curves(history, mode_name)

    return best_model_path, history


def plot_training_curves(history: dict, mode_name: str, save_dir: str = PLOTS_DIR):
    """
    Save loss and accuracy curves (train + validation) for a training run.
    This is what lets a reviewer see at a glance whether the model overfit,
    whether early stopping triggered sensibly, and whether training was stable
    -- rather than just trusting a single final accuracy number.
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss", marker="o")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"Loss Curve -- {mode_name}")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", marker="o")
    axes[1].plot(epochs, history["val_acc"], label="Validation Accuracy", marker="o")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title(f"Accuracy Curve -- {mode_name}")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(save_dir, f"training_curves_{mode_name}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training/validation curves -> {out_path}")


if __name__ == "__main__":
    from src.dataset import get_dataloaders

    train_loader, val_loader, test_loader, class_names = get_dataloaders(mode="preprocessed")
    train_model(train_loader, val_loader, mode_name="preprocessed")
