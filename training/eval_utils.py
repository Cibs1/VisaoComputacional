# training/eval_utils.py

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

# If you want to unnormalize tensors for visualizing misclassified examples
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD  = np.array([0.229, 0.224, 0.225])


# -----------------------------------------------------------
# BASIC REPORTS: CONFUSION MATRIX + CLASSIFICATION REPORT PDF
# -----------------------------------------------------------

def save_confusion_matrix(y_true, y_pred, class_names, out_path):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(14, 12))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"📊 Saved confusion matrix → {out_path}")


def save_classification_report_pdf(y_true, y_pred, class_names, out_pdf_path):
    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4
    )

    c = canvas.Canvas(out_pdf_path, pagesize=letter)
    width, height = letter

    text = c.beginText(40, height - 40)
    text.setFont("Helvetica", 10)

    text.textLine("Classification Report")
    text.textLine("----------------------------------------")
    for line in report.split("\n"):
        text.textLine(line)

    c.drawText(text)
    c.save()

    print(f"📄 Saved classification report PDF → {out_pdf_path}")


# -----------------------------------------------------------
# ROC & PR CURVES (multi-class, one-vs-rest)
# -----------------------------------------------------------

def plot_roc_curves(y_true, y_score, class_names, out_path, max_classes_to_plot=None):
    """
    y_true : (N,) int labels
    y_score: (N, C) probabilities

    We plot One-vs-Rest ROC curves per class.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_classes = y_score.shape[1]

    if max_classes_to_plot is None:
        max_classes_to_plot = n_classes

    plt.figure(figsize=(10, 8))

    for i in range(min(n_classes, max_classes_to_plot)):
        # binary labels for class i
        y_bin = (y_true == i).astype(int)
        if y_bin.sum() == 0:
            continue

        fpr, tpr, _ = roc_curve(y_bin, y_score[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves (One-vs-Rest)")
    plt.legend(fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"📈 Saved ROC curves → {out_path}")


def plot_pr_curves(y_true, y_score, class_names, out_path, max_classes_to_plot=None):
    """
    Precision-Recall curves (One-vs-Rest per class).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_classes = y_score.shape[1]

    if max_classes_to_plot is None:
        max_classes_to_plot = n_classes

    plt.figure(figsize=(10, 8))

    for i in range(min(n_classes, max_classes_to_plot)):
        y_bin = (y_true == i).astype(int)
        if y_bin.sum() == 0:
            continue

        precision, recall, _ = precision_recall_curve(y_bin, y_score[:, i])
        pr_auc = auc(recall, precision)
        plt.plot(recall, precision, label=f"{class_names[i]} (AUC={pr_auc:.2f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves (One-vs-Rest)")
    plt.legend(fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"📈 Saved PR curves → {out_path}")


# -----------------------------------------------------------
# CALIBRATION CURVE (reliability diagram)
# -----------------------------------------------------------

def plot_calibration_curve(y_true, y_score, out_path, n_bins=10):
    """
    Simple calibration curve for multi-class:

    - Take max predicted probability for each sample
    - Check if prediction is correct
    - Bin by confidence and plot expected vs empirical accuracy
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = np.argmax(y_score, axis=1)
    confidences = np.max(y_score, axis=1)
    correctness = (y_pred == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(confidences, bins) - 1

    bin_conf = []
    bin_acc = []

    for b in range(n_bins):
        mask = bin_indices == b
        if not np.any(mask):
            continue
        bin_conf.append(confidences[mask].mean())
        bin_acc.append(correctness[mask].mean())

    if len(bin_conf) == 0:
        print("⚠️ Not enough data to plot calibration curve.")
        return

    plt.figure(figsize=(8, 6))
    plt.plot(bin_conf, bin_acc, "o-", label="Model")
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")

    plt.xlabel("Predicted confidence")
    plt.ylabel("Empirical accuracy")
    plt.title("Calibration Curve (Reliability Diagram)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"📐 Saved calibration curve → {out_path}")


# -----------------------------------------------------------
# PER-CLASS ACCURACY
# -----------------------------------------------------------

def compute_per_class_accuracy(y_true, y_pred, class_names):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    per_class_acc = {}

    for idx, name in enumerate(class_names):
        mask = y_true == idx
        if not np.any(mask):
            per_class_acc[name] = float("nan")
            continue
        per_class_acc[name] = (y_pred[mask] == y_true[mask]).mean()

    return per_class_acc


# -----------------------------------------------------------
# MISCLASSIFIED EXAMPLES GRID
# -----------------------------------------------------------

def save_misclassified_examples_grid(model, data_loader, class_names, device, out_path,
                                     max_images=25, n_cols=5):
    """
    Runs a pass over data_loader, collects up to `max_images` misclassified examples,
    and saves a grid PNG with true/pred labels.

    NOTE: This assumes images were normalized with ImageNet mean/std.
    """
    model.eval()
    images_list = []
    titles = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = probs.argmax(dim=1)

            for img, true_idx, pred_idx in zip(images, labels, preds):
                if true_idx != pred_idx:
                    images_list.append(img.cpu())
                    titles.append(f"T:{class_names[true_idx]} | P:{class_names[pred_idx]}")
                    if len(images_list) >= max_images:
                        break

            if len(images_list) >= max_images:
                break

    if not images_list:
        print("✅ No misclassified examples to visualize.")
        return

    # Unnormalize and convert to HWC
    imgs_np = []
    for img in images_list:
        img_np = img.numpy().transpose(1, 2, 0)  # C,H,W → H,W,C
        img_np = img_np * IMAGENET_STD + IMAGENET_MEAN  # unnormalize
        img_np = np.clip(img_np, 0, 1)
        imgs_np.append(img_np)

    n_images = len(imgs_np)
    n_cols = min(n_cols, n_images)
    n_rows = int(np.ceil(n_images / n_cols))

    plt.figure(figsize=(3 * n_cols, 3 * n_rows))
    for idx, (img_np, title) in enumerate(zip(imgs_np, titles)):
        ax = plt.subplot(n_rows, n_cols, idx + 1)
        ax.imshow(img_np)
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"🖼 Saved misclassified examples grid → {out_path}")
