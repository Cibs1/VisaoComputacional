# training/history_utils.py

import os
import matplotlib
matplotlib.use("Agg")  # headless backend for servers / no-GUI envs
import matplotlib.pyplot as plt


def _safe_get(history, key):
    """Return history[key] if present, else None."""
    return history.get(key, None)


def plot_loss_curve(history, out_path):
    train = _safe_get(history, "train_loss")
    val = _safe_get(history, "val_loss")
    if train is None or val is None or len(train) == 0:
        return

    epochs = range(1, len(train) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train, label="Train Loss")
    plt.plot(epochs, val, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_accuracy_curve(history, out_path):
    train = _safe_get(history, "train_acc")
    val = _safe_get(history, "val_acc")
    if train is None or val is None or len(train) == 0:
        return

    epochs = range(1, len(train) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train, label="Train Accuracy")
    plt.plot(epochs, val, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_f1_curve(history, out_path):
    f1 = _safe_get(history, "val_f1")
    if f1 is None or len(f1) == 0:
        return

    epochs = range(1, len(f1) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, f1, label="Val F1 (macro)")
    plt.xlabel("Epoch")
    plt.ylabel("F1 score")
    plt.title("Validation F1 over epochs")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_balanced_accuracy_curve(history, out_path):
    balacc = _safe_get(history, "val_balacc")
    if balacc is None or len(balacc) == 0:
        return

    epochs = range(1, len(balacc) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, balacc, label="Val Balanced Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Balanced Accuracy")
    plt.title("Validation Balanced Accuracy over epochs")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_auc_curve(history, out_path):
    auc_values = _safe_get(history, "val_auc")
    if auc_values is None or len(auc_values) == 0:
        return

    epochs = range(1, len(auc_values) + 1)
    plt.figure(figsize=(8, 6))
    plt.plot(epochs, auc_values, label="Val AUC (OVR)")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.title("Validation AUC over epochs")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_all_history_plots(history, out_dir):
    """
    Save all available curves:
      - loss_curve.png
      - accuracy_curve.png
      - f1_curve.png
      - balanced_accuracy_curve.png
      - auc_curve.png
    """
    os.makedirs(out_dir, exist_ok=True)

    plot_loss_curve(history, os.path.join(out_dir, "loss_curve.png"))
    plot_accuracy_curve(history, os.path.join(out_dir, "accuracy_curve.png"))
    plot_f1_curve(history, os.path.join(out_dir, "f1_curve.png"))
    plot_balanced_accuracy_curve(history, os.path.join(out_dir, "balanced_accuracy_curve.png"))
    plot_auc_curve(history, os.path.join(out_dir, "auc_curve.png"))
