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
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    roc_auc_score
)

from preprocessing.dataloader_builder import build_dataloaders
from preprocessing.transform_config import REPORT_DIR


# -----------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------
IMAGE_SIZE = 260
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = "training/checkpoints"
RESUME_CKPT = os.path.join(SAVE_DIR, "resume_checkpoint.pth")

USE_AMP = True
GRAD_ACCUM_STEPS = 1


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
# Number of feature blocks to UNFREEZE from the end
# EfficientNet-B2 has features[0:9], we unfreeze the last 4 blocks (5,6,7,8)
UNFREEZE_FROM_BLOCK = 5  # Unfreeze features[5], features[6], features[7], features[8]

def create_model(num_classes=NUM_CLASSES):
    model = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)

    # Freeze early layers (stem + first blocks) - generic features
    for i, block in enumerate(model.features):
        if i < UNFREEZE_FROM_BLOCK:
            for param in block.parameters():
                param.requires_grad = False
        else:
            # Unfreeze later blocks - task-specific features
            for param in block.parameters():
                param.requires_grad = True

    # Replace classification head
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    # Print what's frozen/unfrozen
    frozen = sum(1 for p in model.parameters() if not p.requires_grad)
    trainable = sum(1 for p in model.parameters() if p.requires_grad)
    print(f"📊 Model: {frozen} frozen params, {trainable} trainable params")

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

    try:
        auc = roc_auc_score(y_true, y_score, multi_class="ovr")
    except:
        auc = float("nan")

    return total_loss / len(loader.dataset), acc, f1, bal_acc, auc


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
    # - Backbone (unfrozen blocks): lower LR to preserve pretrained features
    # - Classifier head: higher LR for faster adaptation
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params = list(model.classifier.parameters())
    
    optimizer = optim.Adam([
        {"params": backbone_params, "lr": LEARNING_RATE * 0.1},  # 10x lower for backbone
        {"params": head_params, "lr": LEARNING_RATE}             # full LR for head
    ])
    
    print(f"🎯 Optimizer: backbone LR={LEARNING_RATE*0.1:.0e}, head LR={LEARNING_RATE:.0e}")
    
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler(enabled=USE_AMP)

    start_epoch = 1
    best_val_acc = 0.0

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

        print(f"\n🧪 Epoch {epoch}/{EPOCHS}")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"   Val Loss:   {val_loss:.4f}")
        print(f"   Val Acc:    {val_acc:.4f}")
        print(f"   Val F1:     {val_f1:.4f}")
        print(f"   BalancedAcc:{val_balacc:.4f}")
        print(f"   AUC-OVR:    {val_auc:.4f}")

        # Tensorboard logging
        writer.add_scalar("Val/Acc", val_acc, epoch)
        writer.add_scalar("Val/F1", val_f1, epoch)
        writer.add_scalar("Val/BalancedAcc", val_balacc, epoch)
        writer.add_scalar("Val/AUC", val_auc, epoch)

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
# ENTRY POINT
# -----------------------------------------------------------
if __name__ == "__main__":
    import numpy as np

    print("🚀 Building DataLoaders...")
    train_loader, val_loader, test_loader = build_dataloaders(
        batch_size=BATCH_SIZE, num_workers=4
    )

    print("📚 Classes loaded:", len(GLOBAL_CLASS_NAMES))
    train_model(train_loader, val_loader, GLOBAL_CLASS_NAMES)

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

    # Metrics here (optional; you already print them earlier)
    acc = (y_true == y_pred).mean()
    f1 = f1_score(y_true, y_pred, average="macro")
    balacc = balanced_accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, np.array(pred_probs), multi_class="ovr")
    except:
        auc = float("nan")

    print("\n📊 FINAL TEST METRICS")
    print(f"  ACC = {acc:.4f}")
    print(f"  F1 = {f1:.4f}")
    print(f"  Balanced Acc = {balacc:.4f}")
    print(f"  AUC = {auc:.4f}")

    # -----------------------------
    # SAVE REPORTS
    # -----------------------------
    REPORT_DIR_OUT = os.path.join("training", "reports")
    os.makedirs(REPORT_DIR_OUT, exist_ok=True)

    cm_path = os.path.join(REPORT_DIR_OUT, "confusion_matrix.png")
    pdf_path = os.path.join(REPORT_DIR_OUT, "classification_report.pdf")

    save_confusion_matrix(y_true, y_pred, GLOBAL_CLASS_NAMES, cm_path)
    save_classification_report_pdf(y_true, y_pred, GLOBAL_CLASS_NAMES, pdf_path)

    print("\n✅ Reports generated successfully!")

