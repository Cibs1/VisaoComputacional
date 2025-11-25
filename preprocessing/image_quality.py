import cv2
import numpy as np
import os
from tqdm import tqdm
import json

class ImageQualityAnalyzer:
    def __init__(self, image_paths):
        self.image_paths = image_paths

    # -------------------------
    # 1. Blur Detection
    # -------------------------
    def laplacian_variance(self, img):
        """Compute blur using Laplacian variance (sharp = high variance)."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return lap.var()

    # -------------------------
    # 2. Brightness Score
    # -------------------------
    def brightness_score(self, img):
        """Compute brightness using grayscale mean."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return np.mean(gray)

    # -------------------------
    # 3. Histogram Spread (contrast)
    # -------------------------
    def histogram_spread(self, img):
        """Compute histogram spread as a contrast indicator."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        return float(np.std(hist))

    # -------------------------
    # 4. Full Quality Report
    # -------------------------
    def analyze(self, blur_threshold=50, brightness_low=60, brightness_high=200):
        """
        Analyze all images and classify:
        - blurry images
        - underexposed images
        - overexposed images
        """
        blurry = []
        too_dark = []
        too_bright = []
        bad_contrast = []

        print("\n🔍 Analyzing image quality...")

        for img_path in tqdm(self.image_paths):
            img = cv2.imread(img_path)
            if img is None:
                continue

            # Blur
            blur_val = self.laplacian_variance(img)
            if blur_val < blur_threshold:
                blurry.append(img_path)

            # Brightness
            bright = self.brightness_score(img)
            if bright < brightness_low:
                too_dark.append(img_path)
            elif bright > brightness_high:
                too_bright.append(img_path)

            # Contrast
            contrast = self.histogram_spread(img)
            if contrast < 20:  # heuristic threshold
                bad_contrast.append(img_path)

        return {
            "blurry": blurry,
            "too_dark": too_dark,
            "too_bright": too_bright,
            "bad_contrast": bad_contrast,
        }

    # -------------------------
    # 5. Export as JSON
    # -------------------------
    def export_quality_report(self, results, save_path="preprocessing/quality_report.json"):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        with open(save_path, "w") as f:
            json.dump(results, f, indent=4)

        print(f"📄 Image quality report saved to: {save_path}")

# -----------------------------------------
# Simple validation function for preprocessing
# -----------------------------------------
def is_valid_image(path):
    """
    Returns True if an image can be successfully loaded with cv2.imread.
    Used during preprocessing to filter corrupted files.
    """
    try:
        img = cv2.imread(path)
        if img is None:
            return False
        if img.size == 0:
            return False
        return True
    except Exception:
        return False
