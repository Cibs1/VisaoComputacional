# debug_image_loading.py

import json
import os
from PIL import Image
from tqdm import tqdm

from preprocessing.transform_config import REPORT_DIR


def test_images(split_file, limit=None):
    print(f"\n🔍 Testing image loading for: {split_file}")

    split_path = os.path.join(REPORT_DIR, split_file)

    if not os.path.exists(split_path):
        print("❌ Split file not found:", split_path)
        return

    with open(split_path, "r") as f:
        samples = json.load(f)

    if limit is not None:
        samples = samples[:limit]

    print(f"📦 Number of images to test: {len(samples)}")

    # REAL progress bar
    for entry in tqdm(samples, desc="🖼 Loading images", unit="img"):
        path = entry["path"]

        try:
            # Try opening image with Pillow
            img = Image.open(path)
            img.verify()  # detecting truncated / partial images
            img.close()
        except Exception as e:
            print("\n❌ ERROR LOADING IMAGE:", path)
            print("Reason:", e)
            return

    print("\n✅ All tested images loaded successfully.")


if __name__ == "__main__":
    # Test first 10,000 images initially
    test_images("val_split.json", limit=1000000)
