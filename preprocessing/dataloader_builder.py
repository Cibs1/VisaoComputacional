# preprocessing/dataloader_builder.py

"""
Dataloader Builder Module

Loads train/val/test JSON splits created by preprocess_hagrid.py,
builds PyTorch Datasets, applies augmentations, and constructs
DataLoaders with optional class balancing.

Includes:
 - GLOBAL class ordering (from class_names.json)
 - Heavy augmentation support (StrongMotionBlur, ElasticDistortion, etc.)
 - Progress bars for dataset building
 - Warm-up augmentation batch (prevents first-batch freeze)
 - WeightedRandomSampler (fast version)
"""

import os
import json
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torch
from tqdm import tqdm

from preprocessing.transform_config import (
    IMAGE_SIZE,
    CLASS_BALANCE_MODE,
    REPORT_DIR
)

from preprocessing.augmentations_webcam import (
    get_train_transforms,
    get_val_transforms
)


# ---------------------------------------------------------
# Load global class names (mandatory for consistency)
# ---------------------------------------------------------

CLASS_NAMES_PATH = os.path.join(REPORT_DIR, "class_names.json")
if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(
        f"❌ Missing class_names.json at {CLASS_NAMES_PATH}. "
        f"Run preprocess_hagrid.py before dataloading."
    )

with open(CLASS_NAMES_PATH, "r") as f:
    GLOBAL_CLASS_NAMES = sorted(json.load(f))

GLOBAL_LABEL_MAP = {name: i for i, name in enumerate(GLOBAL_CLASS_NAMES)}


# ---------------------------------------------------------
# Load JSON split file
# ---------------------------------------------------------

def load_split(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Split file not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


# ---------------------------------------------------------
# Dataset class (uses GLOBAL label order)
# ---------------------------------------------------------

class HaGRIDDataset(Dataset):
    """
    Dataset using global label indexing.
    entries: [{"path": "...", "label": "..."}]
    """

    def __init__(self, entries, transform):
        self.entries = entries
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        e = self.entries[idx]
        img = Image.open(e["path"]).convert("RGB")

        tensor = self.transform(img)
        label_idx = GLOBAL_LABEL_MAP[e["label"]]

        return tensor, label_idx


# ---------------------------------------------------------
# Weighted sampler (fast, no image I/O)
# ---------------------------------------------------------

def build_weighted_sampler(entries):
    label_tensor = torch.tensor(
        [GLOBAL_LABEL_MAP[e["label"]] for e in entries],
        dtype=torch.long
    )
    counts = torch.bincount(label_tensor, minlength=len(GLOBAL_LABEL_MAP)).float()
    counts += 1e-6

    total = counts.sum()
    class_weights = total / counts
    sample_weights = class_weights[label_tensor]

    return WeightedRandomSampler(
        sample_weights.double(),
        num_samples=len(entries),
        replacement=True
    )


# ---------------------------------------------------------
# Build dataloaders
# ---------------------------------------------------------

def build_dataloaders(batch_size=32, num_workers=4):

    print("\n📥 Loading dataset splits...")

    train_entries = load_split(os.path.join(REPORT_DIR, "train_split.json"))
    val_entries   = load_split(os.path.join(REPORT_DIR, "val_split.json"))
    test_entries  = load_split(os.path.join(REPORT_DIR, "test_split.json"))

    print(f"   → Train: {len(train_entries):,} images")
    print(f"   → Val:   {len(val_entries):,} images")
    print(f"   → Test:  {len(test_entries):,} images")

    print("\n🛠 Building datasets...")

    BACKGROUND_DIR = os.path.join("data", "backgrounds")  # change path if you want

    # Use progress bars
    train_ds = HaGRIDDataset(
        entries=list(tqdm(train_entries, desc="🔧 Loading train entries")),
        transform=get_train_transforms(IMAGE_SIZE, background_dir=BACKGROUND_DIR)
    )
    val_ds = HaGRIDDataset(
        entries=list(tqdm(val_entries, desc="🔧 Loading val entries")),
        transform=get_val_transforms(IMAGE_SIZE)
    )
    test_ds = HaGRIDDataset(
        entries=list(tqdm(test_entries, desc="🔧 Loading test entries")),
        transform=get_val_transforms(IMAGE_SIZE)
    )

    print("\n⚖ Building DataLoaders...")

    # TRAIN LOADER
    if CLASS_BALANCE_MODE == "weighted_sampler":
        print("⚖️ Using WeightedRandomSampler...")
        sampler = build_weighted_sampler(train_entries)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )

    # VAL & TEST
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    # ---------------------------------------------------
    # Augmentation warm-up (avoids first-batch freeze)
    # ---------------------------------------------------
    print("\n🔥 Warming up augmentation pipeline (1 batch)...")

    warmup_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0      # ALWAYS 0 for warm-up
    )

    for images, labels in tqdm(warmup_loader, total=1, desc="⚙ Warm-up"):
        print(f"   → Warm-up batch OK (size {len(images)})")
        break

    print("🔥 Augmentation kernels cached.")

    # ---------------------------------------------------
    # Sanity check for corrupt images
    # ---------------------------------------------------
    print("\n🧪 Running one-batch sanity check...")

    debug_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    for images, labels in tqdm(debug_loader, total=1, desc="🧪 Sanity batch"):
        print(f"   → Loaded batch successfully ({len(images)} images)")
        break

    print("✅ Sanity check passed.")
    print("✅ DataLoaders ready!\n")

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------
# Standalone execution
# ---------------------------------------------------------

if __name__ == "__main__":
    build_dataloaders()
