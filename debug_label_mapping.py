# debug_label_mapping.py
import os
import json
from preprocessing.dataloader_builder import build_dataloaders
from preprocessing.transform_config import REPORT_DIR

if __name__ == "__main__":
    # Build loaders (no need for workers here)
    train_loader, _, _ = build_dataloaders(batch_size=32, num_workers=0)

    ds = train_loader.dataset
    print("🚩 Dataset label_to_idx:")
    for k, v in sorted(ds.label_to_idx.items(), key=lambda x: x[1]):
        print(f"  idx {v:2d} -> {k}")

    class_names_path = os.path.join(REPORT_DIR, "class_names.json")
    with open(class_names_path, "r") as f:
        global_classes = sorted(json.load(f))

    print("\n🚩 Global class_names.json (index order):")
    for i, name in enumerate(global_classes):
        print(f"  idx {i:2d} -> {name}")
