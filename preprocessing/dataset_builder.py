# preprocessing/dataset_builder.py

"""
Dataset Builder Module

This module loads the HaGRID dataset and applies:
- image quality filtering
- class balancing rules

⚠ NO LONGER performs train/val/test splitting.
Splitting is now handled exclusively in preprocess_hagrid.py
to ensure STRATIFIED and LEAKAGE-FREE splits.

Outputs:
- Cleaned, balanced dataset available through:
    builder.entries = [ { "path": "...", "label": "..." }, ... ]
"""

import os
import json
import random
import cv2
from tqdm import tqdm

from preprocessing.dataset_inspection import DatasetInspector
from preprocessing.image_quality import ImageQualityAnalyzer
from preprocessing.class_balance import ClassBalanceAnalyzer
from preprocessing.transform_config import (
    DATASET_PATH,
    REPORT_DIR,
    CLASS_BALANCE_MODE,
    BLUR_THRESHOLD,
    BRIGHTNESS_LOW,
    BRIGHTNESS_HIGH,
    CONTRAST_THRESHOLD,
)


# ----------------------------------------------------
# Helper
# ----------------------------------------------------

def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"💾 Saved: {path}")


# ----------------------------------------------------
# MAIN DATASET BUILDER
# ----------------------------------------------------

class DatasetBuilder:
    def __init__(self, dataset_path=DATASET_PATH):
        self.dataset_path = dataset_path
        self.inspector = DatasetInspector(dataset_path)

        # After load:
        self.paths = []
        self.labels = []
        self.entries = []   # final unified list


    # ------------------------------------------------
    # Step 1: Load paths and labels
    # ------------------------------------------------
    def load_dataset(self):
        print("\n📥 Loading dataset...", self.dataset_path)
        self.inspector.collect_images()

        self.paths = self.inspector.image_paths
        self.labels = self.inspector.labels

        print(f"   → Images loaded: {len(self.paths)}")

        # Build initial entries list
        self.entries = [
            {"path": p, "label": lbl}
            for p, lbl in zip(self.paths, self.labels)
        ]


    # ------------------------------------------------
    # Step 2: Image Quality Filtering
    # ------------------------------------------------
    def filter_by_quality(self):
        print("\n🔍 Applying image quality filtering...")

        print(f"🧪 Evaluating image quality for {len(self.paths)} images...\n")

        results = {
            "blurry": [],
            "too_dark": [],
            "too_bright": [],
            "bad_contrast": []
        }

        analyzer = ImageQualityAnalyzer(self.paths)

        for img_path, lbl in tqdm(
            list(zip(self.paths, self.labels)),
            total=len(self.paths),
            desc="🧼 Quality filtering",
            unit="img"
        ):
            img = cv2.imread(img_path)

            if img is None:
                results["blurry"].append(img_path)
                continue

            # Blur
            blur_val = analyzer.laplacian_variance(img)
            if blur_val < BLUR_THRESHOLD:
                results["blurry"].append(img_path)

            # Brightness
            bright = analyzer.brightness_score(img)
            if bright < BRIGHTNESS_LOW:
                results["too_dark"].append(img_path)
            elif bright > BRIGHTNESS_HIGH:
                results["too_bright"].append(img_path)

            # Contrast
            contrast = analyzer.histogram_spread(img)
            if contrast < CONTRAST_THRESHOLD:
                results["bad_contrast"].append(img_path)

        # Merge all bad images
        bad_images = set(
            results["blurry"]
            + results["too_dark"]
            + results["too_bright"]
            + results["bad_contrast"]
        )

        print(f"\n🚫 Bad images identified: {len(bad_images)}")

        # Filter clean samples
        good_entries = []
        for e in self.entries:
            if e["path"] not in bad_images:
                good_entries.append(e)

        self.entries = good_entries
        self.paths = [e["path"] for e in self.entries]
        self.labels = [e["label"] for e in self.entries]

        save_json(results, os.path.join(REPORT_DIR, "quality_filtered_images.json"))
        print(f"🧹 Remaining after filtering: {len(self.entries)}")


    # ------------------------------------------------
    # Step 3: Class Balance Analysis + Oversampling
    # ------------------------------------------------
    def balance_classes(self):
        print("\n📊 Analyzing class balance...")

        labels = [e["label"] for e in self.entries]
        analyzer = ClassBalanceAnalyzer(labels)

        analyzer.export_report(os.path.join(REPORT_DIR, "class_balance_report.json"))

        if CLASS_BALANCE_MODE == "none":
            print("   → No class balancing applied.")
            return

        if CLASS_BALANCE_MODE == "oversample_minority":
            print("   → Applying oversampling...\n")
            self._oversample(analyzer)
            return

        print("   → Using WeightedRandomSampler (handled in DataLoader).")


    # Oversampling strategy
    def _oversample(self, analyzer):
        class_counts = analyzer.class_counts
        max_count = max(class_counts.values())

        print(f"   → Target per-class size: {max_count}")

        # Build grouped dict
        grouped = {cls: [] for cls in analyzer.classes}
        for e in self.entries:
            grouped[e["label"]].append(e)

        new_entries = []

        print("\n🔁 Oversampling classes...\n")

        for cls in tqdm(analyzer.classes, desc="📈 Oversampling", unit="class"):
            entries_for_cls = grouped[cls]

            if len(entries_for_cls) >= max_count:
                selected = entries_for_cls[:max_count]
            else:
                repeats = max_count // len(entries_for_cls)
                remainder = max_count % len(entries_for_cls)

                selected = entries_for_cls * repeats + entries_for_cls[:remainder]

            new_entries.extend(selected)

        # Replace dataset
        self.entries = new_entries
        self.paths = [e["path"] for e in new_entries]
        self.labels = [e["label"] for e in new_entries]

        print(f"\n✅ Oversampling complete. New dataset size: {len(self.entries)}")


# ----------------------------------------------------
# Standalone (debug)
# ----------------------------------------------------
if __name__ == "__main__":
    builder = DatasetBuilder()
    builder.load_dataset()
    builder.filter_by_quality()
    builder.balance_classes()
    print("\n🔧 DatasetBuilder completed (no splitting here).")
