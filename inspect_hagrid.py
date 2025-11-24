import os
import cv2
import random
import numpy as np
from collections import defaultdict
from matplotlib import pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------
DATASET_PATH = r"C:\Users\utilizador\Desktop\VisaoComputacional"

# Number of samples to visualize per class
SAMPLES_PER_CLASS = 5

# -----------------------------
# Utility Functions
# -----------------------------

def list_classes(path):
    """List all gesture class folders inside the dataset path."""
    classes = sorted([
        d for d in os.listdir(path)
        if os.path.isdir(os.path.join(path, d))
    ])
    return classes

def count_images(path, classes):
    """Count number of images per class."""
    counts = {}
    for cls in classes:
        full_path = os.path.join(path, cls)
        counts[cls] = len([
            f for f in os.listdir(full_path)
            if f.lower().endswith((".jpg", ".png"))
        ])
    return counts

def get_image_shape(image_path):
    """Get image shape using OpenCV."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    return img.shape  # (H, W, C)

def visualize_random_samples(path, classes, samples_per_class=5):
    """Visualize random samples from each gesture class."""
    for cls in classes:
        full_path = os.path.join(path, cls)
        images = [f for f in os.listdir(full_path) if f.lower().endswith((".jpg", ".png"))]

        print(f"\n🖼 Showing sample images for class: {cls}\n")

        plt.figure(figsize=(15, 3))

        for i in range(samples_per_class):
            img_name = random.choice(images)
            img_path = os.path.join(full_path, img_name)

            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            plt.subplot(1, samples_per_class, i + 1)
            plt.imshow(img)
            plt.title(cls)
            plt.axis("off")

        plt.show()


def inspect_resolutions(path, classes):
    """Calculate statistics about image resolutions."""
    widths = []
    heights = []
    corrupted = []

    for cls in classes:
        full_path = os.path.join(path, cls)
        for img_name in os.listdir(full_path):
            if not img_name.lower().endswith((".jpg", ".png")):
                continue

            img_path = os.path.join(full_path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                corrupted.append(img_path)
                continue

            h, w, _ = img.shape
            widths.append(w)
            heights.append(h)

    print("\n📏 IMAGE RESOLUTION STATS")
    print("---------------------------")
    print(f"Average Width:  {np.mean(widths):.2f}")
    print(f"Average Height: {np.mean(heights):.2f}")
    print(f"Min Width:  {np.min(widths)}   Max Width:  {np.max(widths)}")
    print(f"Min Height: {np.min(heights)}  Max Height: {np.max(heights)}")
    print(f"Corrupted images: {len(corrupted)}")

    if corrupted:
        print("\n⚠️ Corrupted image paths:")
        for img in corrupted[:20]:
            print("  -", img)

    return widths, heights, corrupted


# -----------------------------
# MAIN EXECUTION
# -----------------------------
if __name__ == "__main__":
    print("\n🔍 Inspecting HaGRID Dataset...")
    print("-----------------------------------")

    # 1. List gesture classes
    classes = list_classes(DATASET_PATH)
    print("\n📂 Gesture Classes Found:")
    for cls in classes:
        print(" -", cls)

    # 2. Count images per class
    counts = count_images(DATASET_PATH, classes)
    print("\n📊 Image Count Per Class:")
    for cls, cnt in counts.items():
        print(f"{cls:20}: {cnt}")

    # 3. Class imbalance summary
    total_images = sum(counts.values())
    print("\n📈 Dataset Summary:")
    print(f"Total images: {total_images}")
    print(f"Number of classes: {len(classes)}")

    # 4. Visualize random samples
    visualize_random_samples(DATASET_PATH, classes, SAMPLES_PER_CLASS)

    # 5. Resolution + corruption analysis
    inspect_resolutions(DATASET_PATH, classes)

    print("\n✅ Dataset inspection complete!\n")
