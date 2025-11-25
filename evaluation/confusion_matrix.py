# evaluation/confusion_matrix.py

"""
Confusion Matrix & Metrics Module

This module:
- evaluates the trained model on the test set
- computes confusion matrix
- computes precision, recall, F1 per class
- saves a confusion matrix heatmap
- exports metrics to JSON and Markdown
"""

import os
import torch
import numpy as np
import json
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing.dataloader_builder import build_dataloaders
from training.train import create_model
from training.train import DEVICE, SAVE_DIR


# ---------------------------------------------------------
# 1. Run inference over test set
# ---------------------------------------------------------

def get_all_predictions(model, test_loader):
    model.eval()
    preds = []
    labels = []

    with torch.no_grad():
        for images, lbls in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, predicted = outputs.max(1)

            preds.extend(predicted.cpu().numpy())
            labels.extend(lbls.cpu().numpy())

    return np.array(preds), np.array(labels)


# ---------------------------------------------------------
# 2. Plot confusion matrix
# ---------------------------------------------------------

def plot_confusion_matrix(cm, class_names, save_path="evaluation/confusion_matrix.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(18, 14))
    sns.heatmap(cm, annot=False, cmap="viridis",
                xticklabels=class_names,
                yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"📊 Confusion matrix saved to {save_path}")


# ---------------------------------------------------------
# 3. Save metrics to JSON and Markdown
# ---------------------------------------------------------

def export_metrics(metrics, class_names,
                   json_path="evaluation/classification_report.json",
                   md_path="evaluation/classification_report.md"):

    os.makedirs(os.path.dirname(json_path), exist_ok=True)

    # JSON
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"💾 JSON metrics saved to {json_path}")

    # Markdown
    with open(md_path, "w") as f:
        f.write("# 📊 Classification Report\n\n")

        f.write("## Global Metrics\n")
        f.write(f"- Accuracy: **{metrics['accuracy']:.4f}**\n\n")

        f.write("## Per-Class Metrics\n")
        f.write("| Class | Precision | Recall | F1-score | Support |\n")
        f.write("|-------|-----------|--------|----------|---------|\n")

        for i, cls in enumerate(class_names):
            f.write(
                f"| {cls} | "
                f"{metrics['precision'][i]:.4f} | "
                f"{metrics['recall'][i]:.4f} | "
                f"{metrics['f1'][i]:.4f} | "
                f"{metrics['support'][i]} |\n"
            )

    print(f"📝 Markdown report saved to {md_path}")


# ---------------------------------------------------------
# 4. MAIN FUNCTION — compute everything
# ---------------------------------------------------------

def evaluate_model():
    print("📥 Building DataLoaders (test only)...")
    _, _, test_loader = build_dataloaders(batch_size=32, num_workers=2)

    print("📥 Loading best trained model...")
    best_model_path = os.path.join(SAVE_DIR, "best_model.pth")
    model = create_model().to(DEVICE)
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))

    print("🤖 Running inference on test set...")
    preds, labels = get_all_predictions(model, test_loader)

    # Find class names from dataset
    class_names = sorted(test_loader.dataset.label_to_idx.keys())

    # Confusion matrix
    cm = confusion_matrix(labels, preds)

    # Metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, average=None, zero_division=0
    )

    accuracy = (preds == labels).mean()

    metrics = {
        "accuracy": float(accuracy),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "classes": class_names,
    }

    # Save everything
    plot_confusion_matrix(cm, class_names)
    export_metrics(metrics, class_names)

    print("\n✅ Evaluation complete!")
    return metrics


if __name__ == "__main__":
    evaluate_model()
