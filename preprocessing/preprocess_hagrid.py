# preprocessing/preprocess_hagrid.py

"""
Unified preprocessing pipeline for HaGRID.

This script:
 - Generates dataset report (corruption, resolution, distribution)
 - Applies image quality filtering
 - Applies optional oversampling
 - Performs stratified, leakage-free split (NEW)
 - Saves train/val/test JSON files
 - Saves class_names.json
"""

import os
import json
from sklearn.model_selection import train_test_split

from preprocessing.dataset_builder import DatasetBuilder
from preprocessing.transform_config import REPORT_DIR


def preprocess_hagrid():
    print("🚀 Starting full HaGRID preprocessing pipeline...\n")

    builder = DatasetBuilder()

    # ----------------------------------------------------
    # STEP 1 — load dataset paths & labels
    # ----------------------------------------------------
    builder.load_dataset()

    # Export dataset report (optional)
    dataset_report_path = os.path.join(REPORT_DIR, "dataset_report.json")
    builder.inspector.export_report(dataset_report_path)

    # ----------------------------------------------------
    # STEP 2 — image quality filtering (optional)
    # ----------------------------------------------------
    # builder.filter_by_quality()

    # ----------------------------------------------------
    # STEP 3 — class balancing (oversampling or none)
    # ----------------------------------------------------
    builder.balance_classes()

    # ----------------------------------------------------
    # STEP 4 — STRATIFIED, LEAKAGE-FREE SPLIT  (NEW)
    # ----------------------------------------------------
    print("\n🔀 Performing stratified split (70/15/15)...")

    all_entries = builder.entries   # list of dicts: { "path": ..., "label": ... }
    all_paths = [e["path"] for e in all_entries]
    all_labels = [e["label"] for e in all_entries]

    # 70% train, 30% temp
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        all_paths,
        all_labels,
        test_size=0.30,
        random_state=42,
        stratify=all_labels
    )

    # 15% val, 15% test
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        random_state=42,
        stratify=temp_labels
    )

    # Convert to JSON-friendly format
    train_split = [{"path": p, "label": l} for p, l in zip(train_paths, train_labels)]
    val_split   = [{"path": p, "label": l} for p, l in zip(val_paths, val_labels)]
    test_split  = [{"path": p, "label": l} for p, l in zip(test_paths, test_labels)]

    os.makedirs(REPORT_DIR, exist_ok=True)

    with open(os.path.join(REPORT_DIR, "train_split.json"), "w") as f:
        json.dump(train_split, f, indent=2)

    with open(os.path.join(REPORT_DIR, "val_split.json"), "w") as f:
        json.dump(val_split, f, indent=2)

    with open(os.path.join(REPORT_DIR, "test_split.json"), "w") as f:
        json.dump(test_split, f, indent=2)

    print(f"   ✔ Train: {len(train_split)} images")
    print(f"   ✔ Val:   {len(val_split)} images")
    print(f"   ✔ Test:  {len(test_split)} images")

    # ----------------------------------------------------
    # STEP 5 — save sorted class names
    # ----------------------------------------------------
    class_names = sorted(builder.inspector.classes)
    class_list_path = os.path.join(REPORT_DIR, "class_names.json")

    with open(class_list_path, "w") as f:
        json.dump(class_names, f, indent=4)

    print(f"\n💾 Saved class_names.json ({len(class_names)} classes)")

    print("\n🎉 Preprocessing complete!")


if __name__ == "__main__":
    preprocess_hagrid()
