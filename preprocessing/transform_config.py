# preprocessing/transform_config.py

"""
Central configuration file for all image preprocessing parameters.

This module stores:
- dataset paths
- image dimensions
- normalization constants
- augmentation hyperparameters
- image quality thresholds
- class balancing options

It serves as the single source of truth for the entire preprocessing and
training pipeline, making the codebase cleaner and helping maintain
consistency across modules.

This file directly supports theoretical concepts from:
- TP3 Digital Images (normalization, RGB channels)
- TP4 Colour & Noise (augmentation, noise modeling)
- TP6 Spatial Filters (blur detection)
- TP7 Pattern Recognition (dataset split)
- TP9 Deep Learning (input standardization)
"""

import os

# ---------------------------------------
# 1. DATASET LOCATIONS
# ---------------------------------------

# Path to the dataset root (gesture class folders)
DATASET_PATH = r"C:\Users\utilizador\Desktop\VC_work\VisaoComputacional\HaGRIDv2_dataset_512"

# Where to save reports, analysis, and plots
REPORT_DIR = "preprocessing/reports"
os.makedirs(REPORT_DIR, exist_ok=True)

# ---------------------------------------
# 2. DATASET SPLIT
# ---------------------------------------

TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

USE_CLASS_BALANCING = False  # set True only if needed

assert abs((TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT) - 1.0) < 1e-6, \
    "Train/Val/Test splits must sum to 1!"

# ---------------------------------------
# 3. IMAGE SIZE
# ---------------------------------------

IMAGE_SIZE = 224  # Standard for MobileNetV2, EfficientNet, ResNet

# ---------------------------------------
# 4. NORMALIZATION CONSTANTS (ImageNet)
# ---------------------------------------

# These values are recommended by most modern CV models
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD =  [0.229, 0.224, 0.225]

# ---------------------------------------
# 5. AUGMENTATION HYPERPARAMETERS
# ---------------------------------------

# Geometric augmentations
DO_HORIZONTAL_FLIP = True
ROTATION_DEGREES = 10
PERSPECTIVE_SCALE = 0.3
PERSPECTIVE_PROB = 0.3

# Photometric augmentations
BRIGHTNESS_FACTOR = 0.3
CONTRAST_FACTOR   = 0.3
SATURATION_FACTOR = 0.3
HUE_FACTOR        = 0.05

# Motion blur
MOTION_BLUR_MAX_KERNEL = 7
MOTION_BLUR_PROB = 0.3

# Gaussian Noise
GAUSSIAN_NOISE_STD = 0.02
GAUSSIAN_NOISE_PROB = 0.3

# Random Erasing (Cutout)
RANDOM_ERASING_PROB = 0.3
RANDOM_ERASING_SCALE = (0.02, 0.2)
RANDOM_ERASING_RATIO = (0.3, 3.3)

# ---------------------------------------
# 6. IMAGE QUALITY FILTERING
# ---------------------------------------

# Blur threshold (Laplacian variance)
BLUR_THRESHOLD = 50  # low = blurred

# Brightness thresholds (grayscale mean)
BRIGHTNESS_LOW = 60   # underexposed
BRIGHTNESS_HIGH = 200 # overexposed

# Contrast threshold (histogram std)
CONTRAST_THRESHOLD = 20

# ---------------------------------------
# 7. CLASS BALANCING
# ---------------------------------------

# Options: "none", "weighted_sampler", "oversample_minority"
CLASS_BALANCE_MODE = "weighted_sampler"

# ---------------------------------------
# 8. RANDOM SEED
# ---------------------------------------

RANDOM_SEED = 42
