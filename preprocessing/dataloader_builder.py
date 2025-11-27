# preprocessing/dataloader_builder.py

"""
Dataloader Builder Module

This reads train/val/test split JSON files and creates PyTorch
DataLoaders with correct transforms and optional class balancing.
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

from preprocessing.augmentations import (
    get_train_transforms,
    get_val_transforms
)


# ---------------------------------------------------------
# 1. UTILITY — Load JSON split file
# ---------------------------------------------------------

def load_split(json_path):
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Split file not found: {json_path}")

    with open(json_path, "r") as f:
        return json.load(f)


# ---------------------------------------------------------
# 2. PyTorch Dataset
# ---------------------------------------------------------

class HaGRIDDataset(Dataset):
    def __init__(self, entries, transform):
        """
        entries: list of dicts with keys:
            - path: image path
            - label: gesture name
        transform: torchvision transform pipeline
        """
        self.entries = entries
        self.transform = transform

        # Build label-to-index map (IMPORTANT: sorted!)
        all_labels = sorted(list(set(e["label"] for e in entries)))
        self.label_to_idx = {lbl: i for i, lbl in enumerate(all_labels)}

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        e = self.entries[idx]
        img = Image.open(e["path"]).convert("RGB")

        tensor = self.transform(img)
        label_idx = self.label_to_idx[e["label"]]
        return tensor, label_idx


# ---------------------------------------------------------
# 3. Weighted Sampler (optional)
# ---------------------------------------------------------

def build_weighted_sampler(dataset):
    """
    Creates a WeightedRandomSampler to correct class imbalance.
    Avoid iterating dataset[i] (loads images). Resolve label->idx safely.
    """
    import json
    from pathlib import Path
    import torch
    from torch.utils.data import WeightedRandomSampler

    # Resolve a label->index mapping from several possible sources
    label_map = None

    # 1) dataset may already expose a mapping
    for attr in ("label_to_idx", "class_to_idx", "class_idx", "label_map"):
        if hasattr(dataset, attr):
            label_map = getattr(dataset, attr)
            break

    # 2) dataset may expose class names list
    if label_map is None:
        if hasattr(dataset, "class_names"):
            label_map = {name: i for i, name in enumerate(dataset.class_names)}
        elif hasattr(dataset, "classes"):
            label_map = {name: i for i, name in enumerate(dataset.classes)}

    # 3) try loading reports/class_names.json shipped with preprocessing
    if label_map is None:
        try:
            rpt = Path(__file__).parent / "reports" / "class_names.json"
            if rpt.exists():
                data = json.loads(rpt.read_text(encoding="utf-8"))
                # file may be list or dict
                if isinstance(data, list):
                    label_map = {name: i for i, name in enumerate(data)}
                elif isinstance(data, dict):
                    # assume {class_name: idx}
                    label_map = data
        except Exception:
            label_map = None

    # 4) final fallback: build mapping from dataset.entries (no image I/O)
    if label_map is None:
        if not hasattr(dataset, "entries"):
            raise RuntimeError(
                "Cannot resolve label->index mapping: dataset has no known mapping and no 'entries'."
            )
        unique = sorted({e["label"] for e in dataset.entries})
        label_map = {name: i for i, name in enumerate(unique)}

    # Build label indices tensor without calling dataset[i]
    label_indices = torch.tensor(
        [label_map[e["label"]] for e in dataset.entries],
        dtype=torch.long,
    )

    # Compute counts per class index
    counts = torch.bincount(label_indices, minlength=len(label_map)).float()
    total = counts.sum()

    # Avoid division by zero
    counts = counts + 1e-6

    # Inverse frequency weights
    weights = total / counts
    sample_weights = weights[label_indices]

    return WeightedRandomSampler(
        weights=sample_weights.double(),
        num_samples=len(sample_weights),
        replacement=True,
    )

# ---------------------------------------------------------
# 4. Final DataLoader Builder
# ---------------------------------------------------------

def build_dataloaders(batch_size=32, num_workers=2):
    print("\n📥 Loading dataset splits...")

    train_split = load_split(os.path.join(REPORT_DIR, "train_split.json"))
    val_split   = load_split(os.path.join(REPORT_DIR, "val_split.json"))
    test_split  = load_split(os.path.join(REPORT_DIR, "test_split.json"))

    print(f"   → Train: {len(train_split)} images")
    print(f"   → Val:   {len(val_split)} images")
    print(f"   → Test:  {len(test_split)} images")

    print("\n🛠 Building datasets...")

    # Add progress bars for dataset creation
    train_ds = HaGRIDDataset(
        entries=list(tqdm(train_split, desc="🔧 Building train dataset")),
        transform=get_train_transforms(IMAGE_SIZE)
    )

    val_ds = HaGRIDDataset(
        entries=list(tqdm(val_split, desc="🔧 Building val dataset")),
        transform=get_val_transforms(IMAGE_SIZE)
    )

    test_ds = HaGRIDDataset(
        entries=list(tqdm(test_split, desc="🔧 Building test dataset")),
        transform=get_val_transforms(IMAGE_SIZE)
    )

    print("\n⚖ Building DataLoaders...")

    if CLASS_BALANCE_MODE == "weighted_sampler":
        print("⚖️ Using WeightedRandomSampler")
        sampler = build_weighted_sampler(train_ds)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers
        )

    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # ---------------------------------------------------
    # Debug check: load one batch to catch corrupted images
    # ---------------------------------------------------
    print("\n🔎 Performing one-batch sanity check...")

    # Manually fetch one batch
    first_batch_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0  # IMPORTANT: no multiprocessing for debug
    )

    # Fetch ONLY ONE batch — but show progress inside it
    for images, labels in tqdm(first_batch_loader, total=1, desc="Batch loading"):
        # Show progress inside the batch
        print(f"   → Loaded batch of size {len(images)}")
        break

    print("✅ First batch loaded successfully.")


    print("\n✅ DataLoaders ready!")
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------
# Standalone execution
# ---------------------------------------------------------
if __name__ == "__main__":
    train_loader, val_loader, test_loader = build_dataloaders()
