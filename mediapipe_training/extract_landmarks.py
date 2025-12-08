# mediapipe_training/extract_landmarks.py

"""
Extract hand landmarks from preprocessed images using MediaPipe.

This script processes your existing dataset and extracts 21 hand landmarks (63 features)
from each image. These landmarks are then used to train a lightweight classifier.

Usage:
    python mediapipe_training/extract_landmarks.py

Output:
    - mediapipe_training/data/landmarks_train.npz
    - mediapipe_training/data/landmarks_val.npz
    - mediapipe_training/data/landmarks_test.npz
    - mediapipe_training/data/class_mapping.json
"""

import os
import sys
import json
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing.transform_config import REPORT_DIR

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

OUTPUT_DIR = "mediapipe_training/data"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_landmarks_from_image(image_path):
    """
    Extract hand landmarks from a single image.
    
    Returns:
        landmarks_array: (63,) array of x,y,z coordinates, or None if no hand detected
    """
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    # Convert to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Process with MediaPipe
    results = hands.process(image_rgb)
    
    if not results.multi_hand_landmarks:
        return None
    
    # Extract landmarks (21 points × 3 coordinates = 63 features)
    landmarks = results.multi_hand_landmarks[0]
    landmarks_array = []
    
    for lm in landmarks.landmark:
        landmarks_array.extend([lm.x, lm.y, lm.z])
    
    return np.array(landmarks_array, dtype=np.float32)


def load_split_from_json(split_name):
    """Load image paths and labels from preprocessing split files"""
    split_path = os.path.join(REPORT_DIR, f"{split_name}_split.json")
    
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Split file not found: {split_path}")
    
    with open(split_path, "r") as f:
        data = json.load(f)
    
    return data


def process_split(split_name, class_to_idx):
    """
    Process a split (train/val/test) and extract landmarks.
    
    Returns:
        landmarks: (N, 63) array
        labels: (N,) array
    """
    print(f"\n📂 Processing {split_name} split...")
    
    data = load_split_from_json(split_name)
    
    all_landmarks = []
    all_labels = []
    skipped = 0
    
    for item in tqdm(data, desc=f"Extracting landmarks ({split_name})"):
        image_path = item["path"]
        class_name = item["label"]
        
        # Skip if image doesn't exist
        if not os.path.exists(image_path):
            skipped += 1
            continue
        
        # Extract landmarks
        landmarks = extract_landmarks_from_image(image_path)
        
        if landmarks is None:
            skipped += 1
            continue
        
        all_landmarks.append(landmarks)
        all_labels.append(class_to_idx[class_name])
    
    print(f"✅ Extracted {len(all_landmarks)} samples")
    print(f"⚠️  Skipped {skipped} images (no hand detected or file missing)")
    
    return np.array(all_landmarks), np.array(all_labels)


def main():
    print("🚀 Starting landmark extraction...")
    print("=" * 60)
    
    # Load class names
    class_names_path = os.path.join(REPORT_DIR, "class_names.json")
    if not os.path.exists(class_names_path):
        raise FileNotFoundError(
            f"class_names.json not found. Run preprocess_hagrid.py first."
        )
    
    with open(class_names_path, "r") as f:
        class_names = sorted(json.load(f))
    
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    print(f"📚 Classes: {len(class_names)}")
    print(f"   {', '.join(class_names)}\n")
    
    # Process each split
    for split_name in ["train", "val", "test"]:
        landmarks, labels = process_split(split_name, class_to_idx)
        
        # Save to disk
        output_path = os.path.join(OUTPUT_DIR, f"landmarks_{split_name}.npz")
        np.savez_compressed(
            output_path,
            landmarks=landmarks,
            labels=labels
        )
        print(f"💾 Saved to: {output_path}")
    
    # Save class mapping
    mapping_path = os.path.join(OUTPUT_DIR, "class_mapping.json")
    with open(mapping_path, "w") as f:
        json.dump({
            "class_names": class_names,
            "class_to_idx": class_to_idx
        }, f, indent=2)
    
    print(f"\n✅ Landmark extraction complete!")
    print(f"📁 Data saved to: {OUTPUT_DIR}/")
    print("\n🎯 Next step: python mediapipe_training/train_landmarks_classifier.py")


if __name__ == "__main__":
    main()
