# preprocessing/dataset_builder.py

"""
Dataset Builder Module

This module loads the HaGRID dataset, applies:
- image quality filtering
- class balancing rules
- train/val/test splitting

It outputs:
- train_data.json
- val_data.json
- test_data.json

Each file contains a list of:
{
    "path": "...",
    "label": "gesture_name",
    "class_index": int
}

This module ties together:
- dataset_inspection.py
- image_quality.py
- class_balance.py
- transform_config.py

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
    TRAIN_SPLIT,
    VAL_SPLIT,
    TEST_SPLIT,
    CLASS_BALANCE_MODE,
    BLUR_THRESHOLD,
    BRIGHTNESS_LOW,
    BRIGHTNESS_HIGH,
    CONTRAST_THRESHOLD,
    RANDOM_SEED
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

    # ------------------------------------------------
    # Step 1: Load paths and labels
    # ------------------------------------------------
    def load_dataset(self):
        print("\n📥 Loading dataset...", self.dataset_path)
        self.inspector.collect_images()
        self.paths = self.inspector.image_paths
        self.labels = self.inspector.labels
        print(f"   → Images loaded: {len(self.paths)}")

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

        # Merge bad images
        bad_images = set(
            results["blurry"] +
            results["too_dark"] +
            results["too_bright"] +
            results["bad_contrast"]
        )

        print(f"\n🚫 Bad images identified: {len(bad_images)}")

        # Filter clean samples
        good_paths = []
        good_labels = []

        for p, lbl in zip(self.paths, self.labels):
            if p not in bad_images:
                good_paths.append(p)
                good_labels.append(lbl)

        self.paths = good_paths
        self.labels = good_labels

        # Save report
        save_json(results, os.path.join(REPORT_DIR, "quality_filtered_images.json"))
    
        print(f"🧹 Remaining after filtering: {len(self.paths)}")

    # ------------------------------------------------
    # Step 3: Class Balance Analysis
    # ------------------------------------------------
    def balance_classes(self):
        print("\n📊 Analyzing class balance...")

        analyzer = ClassBalanceAnalyzer(self.labels)
        analyzer.export_report(os.path.join(REPORT_DIR, "class_balance_report.json"))

        if CLASS_BALANCE_MODE == "none":
            print("   → No class balancing applied.")
            return

        if CLASS_BALANCE_MODE == "oversample_minority":
            print("   → Applying oversampling...")
            self._oversample(analyzer)
            return

        # Weighted sampler mode is handled at DataLoader stage.
        print("   → Using WeightedRandomSampler (configured at DataLoader stage).")

    # Oversampling strategy
    def _oversample(self, analyzer):
        """
        Oversample minority classes up to the largest class count.
        Adds progress bars for large datasets.
        """
        class_counts = analyzer.class_counts
        max_count = max(class_counts.values())

        print(f"   → Target per-class size: {max_count}")

        # Build per-class lists
        grouped = {cls: [] for cls in analyzer.classes}
        for p, lbl in tqdm(zip(self.paths, self.labels),
                        total=len(self.paths),
                        desc="🔄 Grouping by class",
                        unit="img"):
            grouped[lbl].append(p)

        new_paths = []
        new_labels = []

        print("\n🔁 Oversampling classes...\n")

        for cls in tqdm(analyzer.classes, desc="📈 Oversampling", unit="class"):
            cls_paths = grouped[cls]

            if len(cls_paths) >= max_count:
                # Undersample
                selected = cls_paths[:max_count]
            else:
                # Oversample with replacement
                repeats = max_count // len(cls_paths)
                remainder = max_count % len(cls_paths)
                selected = cls_paths * repeats + cls_paths[:remainder]

            new_paths.extend(selected)
            new_labels.extend([cls] * len(selected))

        self.paths = new_paths
        self.labels = new_labels

        print("\n✅ Oversampling complete.")
        print(f"   → New dataset size: {len(self.paths)}")

    # ------------------------------------------------
    # Step 4: Train/Val/Test Split
    # ------------------------------------------------
    def split_dataset(self):
        print("\n✂️ Splitting dataset into Train/Val/Test...")

        data = list(zip(self.paths, self.labels))
        random.seed(RANDOM_SEED)
        random.shuffle(data)

        total = len(data)
        train_end = int(total * TRAIN_SPLIT)
        val_end = train_end + int(total * VAL_SPLIT)

        self.train_data = data[:train_end]
        self.val_data   = data[train_end:val_end]
        self.test_data  = data[val_end:]

        print(f"   → Train: {len(self.train_data)}")
        print(f"   → Val:   {len(self.val_data)}")
        print(f"   → Test:  {len(self.test_data)}")

    # ------------------------------------------------
    # Step 5: Export final JSON splits
    # ------------------------------------------------
    def export_splits(self):
        output_files = {
            "train": os.path.join(REPORT_DIR, "train_split.json"),
            "val":   os.path.join(REPORT_DIR, "val_split.json"),
            "test":  os.path.join(REPORT_DIR, "test_split.json"),
        }

        for name, path in output_files.items():
            if name == "train":
                json_data = [
                    {"path": p, "label": lbl}
                    for (p, lbl) in self.train_data
                ]
            elif name == "val":
                json_data = [
                    {"path": p, "label": lbl}
                    for (p, lbl) in self.val_data
                ]
            else:
                json_data = [
                    {"path": p, "label": lbl}
                    for (p, lbl) in self.test_data
                ]

            save_json(json_data, path)


# ----------------------------------------------------
# Standalone execution
# ----------------------------------------------------
if __name__ == "__main__":
    builder = DatasetBuilder()

    builder.load_dataset()
    builder.filter_by_quality()
    builder.balance_classes()
    builder.split_dataset()
    builder.export_splits()

    print("\n✅ Dataset building complete!")
