# training/train.py

import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
import numpy as np

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    roc_auc_score
)

from preprocessing.dataloader_builder import build_dataloaders
from preprocessing.transform_config import REPORT_DIR

from training.history_utils import save_all_history_plots
from training.eval_utils import (
    save_confusion_matrix,
    save_classification_report_pdf,
    plot_roc_curves,
    plot_pr_curves,
    plot_calibration_curve,
    save_misclassified_examples_grid,
)

# -----------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------
IMAGE_SIZE = 260
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = "training/checkpoints"
RESUME_CKPT = os.path.join(SAVE_DIR, "resume_checkpoint.pth")

USE_AMP = True
GRAD_ACCUM_STEPS = 1

REPORT_DIR_OUT = os.path.join("training", "reports")


# -----------------------------------------------------------
# LOAD GLOBAL CLASS NAMES
# -----------------------------------------------------------
CLASS_NAMES_PATH = os.path.join(REPORT_DIR, "class_names.json")
if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError("❌ class_names.json missing!")

with open(CLASS_NAMES_PATH, "r") as f:
    GLOBAL_CLASS_NAMES = sorted(json.load(f))
NUM_CLASSES = len(GLOBAL_CLASS_NAMES)


# -----------------------------------------------------------
# MODEL CREATION — EfficientNet-B2 (partial fine-tuning)
# -----------------------------------------------------------
# EfficientNet-B2 has features[0:9] blocks
# Freeze early layers (generic), unfreeze later layers (task-specific)
UNFREEZE_FROM_BLOCK = 5  # Unfreeze features[5], [6], [7], [8]

def create_model(num_classes=NUM_CLASSES):
    model = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)

    # Partial freeze: keep early blocks frozen, unfreeze later blocks
    for i, block in enumerate(model.features):
        if i < UNFREEZE_FROM_BLOCK:
            for param in block.parameters():
                param.requires_grad = False
        else:
            for param in block.parameters():
                param.requires_grad = True

    # Replace classification head
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    # Print summary
    frozen = sum(1 for p in model.parameters() if not p.requires_grad)
    trainable = sum(1 for p in model.parameters() if p.requires_grad)
    print(f"📊 Model: {frozen} frozen params, {trainable} trainable params")
    print(f"   Frozen: features[0:{UNFREEZE_FROM_BLOCK}]")
    print(f"   Trainable: features[{UNFREEZE_FROM_BLOCK}:9] + classifier")

    return model


# -----------------------------------------------------------
# TRAINING ONE EPOCH
# -----------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    step_count = 0

    pbar = tqdm(loader, desc=f"Training Epoch {epoch}", dynamic_ncols=True)

    for images, labels in pbar:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        step_count += 1

        with autocast(enabled=USE_AMP):
            outputs = model(images)
            loss = criterion(outputs, labels) / GRAD_ACCUM_STEPS

        scaler.scale(loss).backward()

        if step_count % GRAD_ACCUM_STEPS == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        total_loss += loss.item() * images.size(0) * GRAD_ACCUM_STEPS
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({
            "loss": f"{loss.item() * GRAD_ACCUM_STEPS:.4f}",
            "acc": f"{correct / total:.4f}"
        })

    return total_loss / total, correct / total


# -----------------------------------------------------------
# VALIDATION (with metrics: F1, balanced acc, AUC)
# -----------------------------------------------------------
def validate(model, loader, criterion, epoch):
    model.eval()
    total_loss = 0

    true_labels = []
    pred_labels = []
    pred_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            with autocast(enabled=USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            probs = torch.softmax(outputs, dim=1)
            _, predicted = probs.max(1)

            true_labels.extend(labels.cpu().numpy())
            pred_labels.extend(predicted.cpu().numpy())
            pred_probs.extend(probs.cpu().numpy())

    # convert to numpy
    y_true = np.array(true_labels)
    y_pred = np.array(pred_labels)
    y_score = np.array(pred_probs)

    # ------------- METRICS -------------
    acc = (y_true == y_pred).mean()
    f1 = f1_score(y_true, y_pred, average="macro")
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    # Robust AUC computation
    unique_labels = np.unique(y_true)
    if unique_labels.shape[0] < 2:
        # AUC is undefined if only one class is present
        auc_val = float("nan")
    else:
        try:
            # restrict to actually present labels
            auc_val = roc_auc_score(
                y_true,
                y_score,
                multi_class="ovr",
                labels=unique_labels
            )
        except Exception as e:
            print(f"[WARN] AUC computation failed: {e}")
            auc_val = float("nan")

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, acc, f1, bal_acc, auc_val



# -----------------------------------------------------------
# SAVE RESUME CHECKPOINT
# -----------------------------------------------------------
def save_resume_checkpoint(model, optimizer, scheduler, scaler, epoch, best_val_acc, class_names):
    os.makedirs(SAVE_DIR, exist_ok=True)

    ckpt = {
        "epoch": epoch,
        "best_val_acc": best_val_acc,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "class_names": class_names,
    }

    torch.save(ckpt, RESUME_CKPT)
    print(f"💾 Saved resume checkpoint at epoch {epoch}")


# -----------------------------------------------------------
# TRAINING MAIN FUNCTION
# -----------------------------------------------------------
def train_model(train_loader, val_loader, class_names):

    model = create_model(len(class_names)).to(DEVICE)
    
    # Discriminative learning rates:
    # - Backbone (unfrozen blocks): 10x lower LR to preserve pretrained features
    # - Classifier head: full LR for faster adaptation
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params = list(model.classifier.parameters())
    
    optimizer = optim.Adam([
        {"params": backbone_params, "lr": LEARNING_RATE * 0.1},
        {"params": head_params, "lr": LEARNING_RATE}
    ])
    print(f"🎯 Optimizer: backbone LR={LEARNING_RATE*0.1:.0e}, head LR={LEARNING_RATE:.0e}")
    
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler(enabled=USE_AMP)

    start_epoch = 1
    best_val_acc = 0.0

    # history for plots
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_f1": [],
        "val_balacc": [],
        "val_auc": []
    }

    # Optional resume
    if os.path.exists(RESUME_CKPT):
        print("\n🟡 Found resume checkpoint!")
        ans = input("Resume training? (y/n): ").strip().lower()

        if ans == "y":
            ckpt = torch.load(RESUME_CKPT, map_location=DEVICE)

            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            scaler.load_state_dict(ckpt["scaler_state"])

            start_epoch = ckpt["epoch"] + 1
            best_val_acc = ckpt["best_val_acc"]

            print(f"🔄 Resuming from epoch {start_epoch}\n")
        else:
            print("❌ Starting fresh...\n")

    writer = SummaryWriter(log_dir="training/logs")
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR_OUT, exist_ok=True)

    # Training loop
    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, epoch
        )
        val_loss, val_acc, val_f1, val_balacc, val_auc = validate(
            model, val_loader, criterion, epoch
        )

        scheduler.step()

        # Store in history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["val_balacc"].append(val_balacc)
        history["val_auc"].append(val_auc)

        epoch_time = time.time() - epoch_start
        eta = (EPOCHS - epoch) * epoch_time

        print(f"\n🧪 Epoch {epoch}/{EPOCHS}")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"   Val Loss:   {val_loss:.4f}")
        print(f"   Val Acc:    {val_acc:.4f}")
        print(f"   Val F1:     {val_f1:.4f}")
        print(f"   BalancedAcc:{val_balacc:.4f}")
        print(f"   AUC-OVR:    {val_auc:.4f}")
        print(f"⏱ Epoch time: {epoch_time/60:.2f} min | ETA: {eta/60:.1f} min")

        # Tensorboard logging
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        writer.add_scalar("Val/F1", val_f1, epoch)
        writer.add_scalar("Val/BalancedAcc", val_balacc, epoch)
        writer.add_scalar("Val/AUC", val_auc, epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        # best model update
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "state_dict": model.state_dict(),
                "class_names": class_names
            }, os.path.join(SAVE_DIR, "best_model.pth"))
            print(f"💾 New Best Model Saved! acc={val_acc:.4f}")

        save_resume_checkpoint(model, optimizer, scheduler, scaler, epoch, best_val_acc, class_names)

    writer.close()
    print("\n🎉 Training complete!")

    # Save training curves
    save_all_history_plots(history, REPORT_DIR_OUT)

    return model, history


# -----------------------------------------------------------
# ENTRY POINT
# -----------------------------------------------------------
if __name__ == "__main__":
    print("🚀 Building DataLoaders...")
    train_loader, val_loader, test_loader = build_dataloaders(
        batch_size=BATCH_SIZE, num_workers=4
    )

    print("📚 Classes loaded:", len(GLOBAL_CLASS_NAMES))
    final_model, history = train_model(train_loader, val_loader, GLOBAL_CLASS_NAMES)

    # ============================================================
    # FINAL TEST EVALUATION + REPORT GENERATION
    # ============================================================
    best_model_path = os.path.join(SAVE_DIR, "best_model.pth")
    ckpt = torch.load(best_model_path, map_location=DEVICE)

    final_model = create_model(len(ckpt["class_names"])).to(DEVICE)
    final_model.load_state_dict(ckpt["state_dict"])

    print("\n🧪 Evaluating best model on test set...")
    crit = nn.CrossEntropyLoss()

    # Collect predictions for metrics + confusion matrix + report
    final_model.eval()
    true_labels = []
    pred_labels = []
    pred_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = final_model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = probs.max(1)

            true_labels.extend(labels.cpu().numpy())
            pred_labels.extend(predicted.cpu().numpy())
            pred_probs.extend(probs.cpu().numpy())

    y_true = np.array(true_labels)
    y_pred = np.array(pred_labels)
    y_score = np.array(pred_probs)

    # Metrics here
    acc = (y_true == y_pred).mean()
    f1 = f1_score(y_true, y_pred, average="macro")
    balacc = balanced_accuracy_score(y_true, y_pred)
    unique_labels = np.unique(y_true)
    if unique_labels.shape[0] < 2:
        auc_test = float("nan")
    else:
        try:
            auc_test = roc_auc_score(
                y_true,
                y_score,
                multi_class="ovr",
                labels=unique_labels
            )
        except Exception as e:
            print(f"[WARN] Test AUC computation failed: {e}")
            auc_test = float("nan")

    print("\n📊 FINAL TEST METRICS")
    print(f"  ACC = {acc:.4f}")
    print(f"  F1 = {f1:.4f}")
    print(f"  Balanced Acc = {balacc:.4f}")
    print(f"  AUC = {auc_test:.4f}")

    # -----------------------------
    # SAVE REPORTS
    # -----------------------------
    os.makedirs(REPORT_DIR_OUT, exist_ok=True)

    cm_path = os.path.join(REPORT_DIR_OUT, "confusion_matrix.png")
    pdf_path = os.path.join(REPORT_DIR_OUT, "classification_report.pdf")
    roc_path = os.path.join(REPORT_DIR_OUT, "roc_curves.png")
    pr_path = os.path.join(REPORT_DIR_OUT, "pr_curves.png")
    calib_path = os.path.join(REPORT_DIR_OUT, "calibration_curve.png")
    miscl_path = os.path.join(REPORT_DIR_OUT, "misclassified_examples.png")

    save_confusion_matrix(y_true, y_pred, GLOBAL_CLASS_NAMES, cm_path)
    save_classification_report_pdf(y_true, y_pred, GLOBAL_CLASS_NAMES, pdf_path)
    plot_roc_curves(y_true, y_score, GLOBAL_CLASS_NAMES, roc_path, max_classes_to_plot=10)
    plot_pr_curves(y_true, y_score, GLOBAL_CLASS_NAMES, pr_path, max_classes_to_plot=10)
    plot_calibration_curve(y_true, y_score, calib_path)
    save_misclassified_examples_grid(final_model, test_loader, GLOBAL_CLASS_NAMES, DEVICE, miscl_path)

    print("\n✅ Reports generated successfully!")
