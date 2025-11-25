import os
import torch
from collections import Counter
import json
import matplotlib.pyplot as plt
from torch.utils.data import WeightedRandomSampler
import numpy as np


class ClassBalanceAnalyzer:
    def __init__(self, labels):
        """
        labels: list of class names (strings), one entry per image.
        Example:
            ["fist", "fist", "palm", "ok", ...]
        """
        self.labels = labels
        self.class_counts = Counter(labels)
        self.classes = sorted(list(self.class_counts.keys()))

    # ----------------------------------------------
    # 1. Plot class distribution
    # ----------------------------------------------
    def plot_distribution(self, output_path="preprocessing/class_distribution.png"):
        counts = [self.class_counts[c] for c in self.classes]

        plt.figure(figsize=(16, 8))
        plt.bar(self.classes, counts)
        plt.xticks(rotation=90)
        plt.title("HaGRID Class Distribution")
        plt.ylabel("Number of Images")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

        print(f"📊 Class distribution saved to {output_path}")

    # ----------------------------------------------
    # 2. Compute imbalance ratios
    # ----------------------------------------------
    def imbalance_ratios(self):
        max_count = max(self.class_counts.values())
        ratios = {cls: round(max_count / cnt, 2)
                  for cls, cnt in self.class_counts.items()}
        return ratios

    # ----------------------------------------------
    # 3. Compute sampling weights for PyTorch
    # ----------------------------------------------
    def compute_sampling_weights(self):
        total_images = sum(self.class_counts.values())
        weights = {cls: total_images / count
                   for cls, count in self.class_counts.items()}

        return weights

    # ----------------------------------------------
    # 4. Create PyTorch WeightedRandomSampler
    # ----------------------------------------------
    def create_sampler(self, dataset):
        """
        dataset: list of tuples (path, label_index)
        """
        label_indices = [lbl for _, lbl in dataset]
        counts = Counter(label_indices)
        total = sum(counts.values())

        weights = {cls_idx: total / cnt for cls_idx, cnt in counts.items()}
        sample_weights = [weights[lbl] for lbl in label_indices]

        return WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(sample_weights),
            replacement=True
        )

    # ----------------------------------------------
    # 5. Export class balance report (REQUIRED)
    # ----------------------------------------------
    def export_report(self, output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        report = {
            "class_counts": dict(self.class_counts),
            "imbalance_ratios": self.imbalance_ratios()
        }

        with open(output_path, "w") as f:
            json.dump(report, f, indent=4)

        print(f"📄 Class balance report saved to: {output_path}")


# --------------------------------------------------------------
# 6. Simple class balancing helper for preprocessing
# --------------------------------------------------------------
def balance_classes(samples, max_per_class=None):
    """
    Balances the dataset by limiting each class to max_per_class samples
    OR oversampling smaller classes to match the largest class.

    samples: list of dictionaries:
        [{"path": ..., "label": ...}, ...]

    max_per_class:
        - If None => oversample small classes to match the largest
        - If number => clamp all classes to this sample size

    Returns:
        A new balanced list of samples.
    """
    # Group samples by class
    grouped = {}
    for entry in samples:
        lbl = entry["label"]
        if lbl not in grouped:
            grouped[lbl] = []
        grouped[lbl].append(entry)

    # Determine target size for each class
    if max_per_class is None:
        target_size = max(len(v) for v in grouped.values())
    else:
        target_size = max_per_class

    balanced = []

    for lbl, items in grouped.items():
        if len(items) >= target_size:
            # Undersample
            balanced.extend(items[:target_size])
        else:
            # Oversample with replacement
            repeats = target_size // len(items)
            remainder = target_size % len(items)
            balanced.extend(items * repeats)
            balanced.extend(items[:remainder])

    print(f"🟦 Class balancing completed. Target size per class: {target_size}")
    print(f"🟩 Output samples: {len(balanced)}")

    return balanced
