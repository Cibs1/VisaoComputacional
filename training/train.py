# training/train.py

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision import models
from tqdm import tqdm

from preprocessing.dataloader_builder import build_dataloaders
from preprocessing.transform_config import REPORT_DIR

# ---------------------------------------
# CONFIGURATION
# ---------------------------------------
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_DIR = "training/checkpoints"
RESUME_CKPT = os.path.join(SAVE_DIR, "resume_checkpoint.pth")

# ---------------------------------------
# LOAD GLOBAL CLASS NAMES
# ---------------------------------------
CLASS_NAMES_PATH = os.path.join(REPORT_DIR, "class_names.json")
if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(
        f"❌ class_names.json not found at {CLASS_NAMES_PATH}. "
        f"Run preprocess_hagrid.py first."
    )

with open(CLASS_NAMES_PATH, "r") as f:
    GLOBAL_CLASS_NAMES = sorted(json.load(f))

NUM_CLASSES = len(GLOBAL_CLASS_NAMES)


# ---------------------------------------
# MODEL CREATION
# ---------------------------------------
def create_model(num_classes=NUM_CLASSES):
    model = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.IMAGENET1K_V2
    )
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


# ---------------------------------------
# TRAINING LOOP
# ---------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Training Epoch {epoch}")

    for images, labels in pbar:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({"loss": loss.item()})

    return total_loss / total, correct / total


# ---------------------------------------
# VALIDATION LOOP
# ---------------------------------------
def validate(model, loader, criterion, epoch):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


# ---------------------------------------
# SAVE RESUME CHECKPOINT
# ---------------------------------------
def save_resume_checkpoint(model, optimizer, scheduler, epoch, best_val_acc, class_names):
    os.makedirs(SAVE_DIR, exist_ok=True)

    ckpt = {
        "epoch": epoch,
        "best_val_acc": best_val_acc,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "class_names": class_names
    }

    torch.save(ckpt, RESUME_CKPT)
    print(f"💾 Saved resume checkpoint at epoch {epoch}")


# ---------------------------------------
# MAIN TRAINING FUNCTION (WITH RESUME)
# ---------------------------------------
def train_model(train_loader, val_loader, class_names):

    # -------------------------------------------------
    # OPTION A — AUTO-DETECT CHECKPOINT WITH CONFIRMATION
    # -------------------------------------------------
    start_epoch = 1
    best_val_acc = 0.0

    model = create_model(len(class_names)).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    if os.path.exists(RESUME_CKPT):
        print("\n🟡 Resume checkpoint detected!")
        ans = input("Do you want to resume training? (y/n): ").strip().lower()

        if ans == "y":
            ckpt = torch.load(RESUME_CKPT, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])

            start_epoch = ckpt["epoch"] + 1
            best_val_acc = ckpt["best_val_acc"]

            print(f"🔄 Resuming from epoch {start_epoch} (best val acc {best_val_acc:.4f})")
        else:
            print("❌ Resume canceled. Starting fresh...")

    writer = SummaryWriter(log_dir="training/logs")
    os.makedirs(SAVE_DIR, exist_ok=True)

    # -------------------------------------------------
    # TRAINING LOOP
    # -------------------------------------------------
    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, epoch)
        val_loss, val_acc = validate(model, val_loader, criterion, epoch)

        scheduler.step()

        print(f"\nEpoch {epoch}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")

        # TensorBoard logging
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)

        # Update best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(SAVE_DIR, "best_model.pth")

            torch.save({
                "state_dict": model.state_dict(),
                "class_names": class_names
            }, save_path)

            print(f"💾 Saved NEW best model — val acc: {val_acc:.4f}")

        # Always save resume checkpoint
        save_resume_checkpoint(model, optimizer, scheduler, epoch, best_val_acc, class_names)

    writer.close()
    print("Training complete!")


# ---------------------------------------
# ENTRY POINT
# ---------------------------------------
if __name__ == "__main__":
    print("🚀 Building DataLoaders...")
    train_loader, val_loader, test_loader = build_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=2
    )

    class_names = GLOBAL_CLASS_NAMES
    print(f"📚 Class names ({len(class_names)}): {class_names}")

    print("🎯 Starting training...")
    train_model(train_loader, val_loader, class_names)

    # Load best model
    best_model_path = os.path.join(SAVE_DIR, "best_model.pth")
    checkpoint = torch.load(best_model_path, map_location=DEVICE)

    best_model = create_model(len(checkpoint["class_names"])).to(DEVICE)
    best_model.load_state_dict(checkpoint["state_dict"])

    print("🧪 Evaluating on test set...")
    test_loss, test_acc = validate(
        best_model, test_loader, nn.CrossEntropyLoss(), epoch=0
    )

    print(f"\n📊 Final Test Accuracy: {test_acc:.4f}")
