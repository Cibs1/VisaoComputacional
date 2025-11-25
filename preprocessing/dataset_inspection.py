import os
from glob import glob
import json
from collections import Counter
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

class DatasetInspector:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.classes = self._list_classes()
        self.image_paths = []
        self.labels = []

    def _list_classes(self):
        """Return list of class folders, ignoring hidden/system folders."""
        classes = sorted([
            d for d in os.listdir(self.dataset_path)
            if os.path.isdir(os.path.join(self.dataset_path, d))
            and not d.startswith(".")
        ])
        return classes

    def collect_images(self):
        """Collect all image paths and labels WITH progress bars."""

        print(f"\n📸 Scanning {len(self.classes)} gesture classes...\n")

        self.image_paths = []
        self.labels = []

        # Progress bar for classes
        for cls in tqdm(self.classes, desc="📁 Classes", unit="class"):
            folder = os.path.join(self.dataset_path, cls)

            # List images
            img_paths = (
                glob(os.path.join(folder, "*.jpg")) +
                glob(os.path.join(folder, "*.png"))
            )

            # Progress bar per class
            for img in tqdm(img_paths, desc=f"  🖼 {cls}", leave=False, unit="img"):
                self.image_paths.append(img)
                self.labels.append(cls)

        print(f"\n✅ Finished scanning images. Total images found: {len(self.image_paths)}")

    def compute_class_distribution(self):
        return Counter(self.labels)

    def detect_corrupted_images(self):
        corrupted = []
        #for img_path in self.image_paths:
        #    img = cv2.imread(img_path)
        #    if img is None:
        #        corrupted.append(img_path)
        return corrupted

    def compute_resolution_stats(self):
        widths, heights = [], []

        for img_path in self.image_paths:
            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w = img.shape[:2]
            widths.append(w)
            heights.append(h)

        stats = {
            "width_avg": float(np.mean(widths)),
            "height_avg": float(np.mean(heights)),
            "width_min": int(np.min(widths)),
            "width_max": int(np.max(widths)),
            "height_min": int(np.min(heights)),
            "height_max": int(np.max(heights)),
        }
        return stats

    def plot_class_distribution(self, output_path="class_distribution.png"):
        dist = self.compute_class_distribution()

        plt.figure(figsize=(14, 8))
        plt.bar(dist.keys(), dist.values())
        plt.xticks(rotation=90)
        plt.title("Class Distribution in HaGRID")
        plt.ylabel("Number of Images")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    def export_report(self, save_path="preprocessing/dataset_report.json"):
        #corrupted = self.detect_corrupted_images()
        #res_stats = self.compute_resolution_stats()
        dist = self.compute_class_distribution()

        report = {
            "num_classes": len(self.classes),
            "num_images": len(self.image_paths),
            "classes": self.classes,
            "class_distribution": dist,
            "resolution_stats": "SKIPPED FOR HAGRID",
            #"corrupted_images": corrupted,
        }

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(report, f, indent=4)

        print(f"📄 Dataset report saved to: {save_path}")
