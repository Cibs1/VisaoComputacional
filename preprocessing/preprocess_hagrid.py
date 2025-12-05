# preprocessing/preprocess_hagrid.py

"""
Unified preprocessing pipeline for HaGRID.

This script:
 - Generates dataset report (corruption, resolution, distribution)
 - Applies image quality filtering
 - Applies optional oversampling
 - Splits dataset into train/val/test JSON
 - Saves class_names.json
"""

import os
import json

from preprocessing.dataset_builder import DatasetBuilder
from preprocessing.transform_config import REPORT_DIR


def preprocess_hagrid():
    print("🚀 Starting full HaGRID preprocessing pipeline...\n")

    builder = DatasetBuilder()

    # STEP 1 — load dataset paths & labels
    builder.load_dataset()

    # (NEW) STEP 1.5 — export dataset analysis report
    dataset_report_path = os.path.join(REPORT_DIR, "dataset_report.json")
    builder.inspector.export_report(dataset_report_path)

    # STEP 2 — image quality filtering
    #builder.filter_by_quality()

    # STEP 3 — class balancing (oversampling or none, sampler later)
    builder.balance_classes()

    # STEP 4 — split dataset
    builder.split_dataset()

    # STEP 5 — export train/val/test JSON files
    builder.export_splits()

    # STEP 6 — save sorted class names (always from inspector)
    class_names = sorted(builder.inspector.classes)
    os.makedirs(REPORT_DIR, exist_ok=True)
    class_list_path = os.path.join(REPORT_DIR, "class_names.json")

    with open(class_list_path, "w") as f:
        json.dump(class_names, f, indent=4)

    print(f"💾 Saved class_names.json ({len(class_names)} classes)")

    print("\n🎉 Preprocessing complete!")


if __name__ == "__main__":
    preprocess_hagrid()
