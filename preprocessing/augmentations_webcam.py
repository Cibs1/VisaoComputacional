# preprocessing/augmentations_webcam.py

import os
import random
import glob

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision import transforms
from torchvision.transforms import functional as F

# ============================================================
#  LIGHTWEIGHT, WEBCAM-FOCUSED AUGMENTATIONS
#  + HYBRID BACKGROUND RANDOMIZATION
# ============================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class EnsurePIL:
    """
    Guarantees the input is always a PIL Image.
    """
    def __call__(self, img):
        if isinstance(img, Image.Image):
            return img
        if torch.is_tensor(img):
            return F.to_pil_image(img)
        if isinstance(img, np.ndarray):
            return Image.fromarray(img)
        raise TypeError(f"EnsurePIL: unsupported type {type(img)}")


# ------------------------------------------------------------
# 1. RANDOM GAMMA (lighting)
# ------------------------------------------------------------
class RandomGamma:
    def __init__(self, min_gamma=0.6, max_gamma=1.8, p=0.4):
        self.min_gamma = min_gamma
        self.max_gamma = max_gamma
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        gamma = random.uniform(self.min_gamma, self.max_gamma)
        img_np = np.array(img).astype(np.float32) / 255.0
        corrected = np.power(img_np, gamma)
        corrected = (corrected * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(corrected)


# ------------------------------------------------------------
# 2. GAUSSIAN NOISE (sensor noise)
# ------------------------------------------------------------
class AddGaussianNoise(torch.nn.Module):
    """
    Tensor-based Gaussian noise.

    Ensures:
    - Input: torch.Tensor (C, H, W)
    - Output: torch.Tensor (C, H, W)
    """
    def __init__(self, mean=0.0, std=0.03, p=0.4):
        super().__init__()
        self.mean = mean
        self.std = std
        self.p = p

    def forward(self, x):
        if random.random() > self.p:
            return x

        # Expects tensor input (after ToTensor)
        if torch.is_tensor(x):
            noise = torch.randn_like(x) * self.std + self.mean
            return torch.clamp(x + noise, 0.0, 1.0)
        
        # Fallback for PIL (shouldn't happen in normal pipeline)
        if isinstance(x, Image.Image):
            x = F.to_tensor(x)
            noise = torch.randn_like(x) * self.std + self.mean
            return torch.clamp(x + noise, 0.0, 1.0)
        
        return x


# ------------------------------------------------------------
# 3. RANDOM OCCLUSION (small blocks)
# ------------------------------------------------------------
class RandomOcclusion:
    """
    Adds random rectangular occlusions to image.
    Input: PIL Image
    Output: PIL Image
    """
    def __init__(self, p=0.3, max_patches=2):
        self.p = p
        self.max_patches = max_patches

    def __call__(self, img):
        if isinstance(img, torch.Tensor):
            img = F.to_pil_image(img)
        if random.random() > self.p:
            return img

        img_np = np.array(img)
        h, w, _ = img_np.shape

        for _ in range(random.randint(1, self.max_patches)):
            box_w = random.randint(w // 10, w // 4)
            box_h = random.randint(h // 10, h // 4)
            x1 = random.randint(0, max(0, w - box_w))
            y1 = random.randint(0, max(0, h - box_h))
            color = random.randint(0, 255)
            img_np[y1:y1 + box_h, x1:x1 + box_w] = color

        return Image.fromarray(img_np)  # Return PIL, not tensor


# ------------------------------------------------------------
# 4. HYBRID BACKGROUND RANDOMIZATION
#    (solid, gradient, noise, photo backgrounds)
# ------------------------------------------------------------
class RandomWebcamBackground:
    """
    Replaces the background outside a central ellipse with random
    backgrounds to make the model robust to background changes.

    Modes:
      - solid color
      - gradient
      - noise
      - random photo (if background_dir has images)
    """
    def __init__(self, background_dir=None, p=0.6):
        self.p = p
        self.background_dir = background_dir
        self.bg_paths = []

        if background_dir is not None and os.path.isdir(background_dir):
            exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
            for ext in exts:
                self.bg_paths.extend(glob.glob(os.path.join(background_dir, ext)))

        if self.bg_paths:
            print(f"🖼 RandomWebcamBackground: found {len(self.bg_paths)} background images in {background_dir}")
        else:
            if background_dir is not None:
                print(f"⚠ RandomWebcamBackground: no background images found in {background_dir}. Photo mode disabled.")

    def _random_solid(self, size):
        w, h = size
        # random somewhat realistic color (not crazy neon)
        base = np.random.randint(40, 220)
        jitter = np.random.randint(-30, 30, size=3)
        color = np.clip(base + jitter, 0, 255).astype(np.uint8)
        return Image.new("RGB", (w, h), tuple(int(c) for c in color))

    def _random_gradient(self, size):
        w, h = size
        base = np.random.randint(40, 220)
        grad = np.tile(np.linspace(-40, 40, w, dtype=np.float32), (h, 1))
        img = np.clip(base + grad, 0, 255).astype(np.uint8)
        img_rgb = np.stack([img] * 3, axis=-1)
        return Image.fromarray(img_rgb)

    def _random_noise(self, size):
        w, h = size
        img = np.random.randint(0, 255, size=(h, w, 3), dtype=np.uint8)
        return Image.fromarray(img)

    def _random_photo(self, size):
        if not self.bg_paths:
            return self._random_solid(size)

        path = random.choice(self.bg_paths)
        bg = Image.open(path).convert("RGB")
        return bg.resize(size, Image.BILINEAR)

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img = img.convert("RGB")
        w, h = img.size

        # Choose a background mode
        modes = ["solid", "gradient", "noise"]
        if self.bg_paths:
            modes.append("photo")

        mode = random.choice(modes)

        if mode == "solid":
            bg = self._random_solid((w, h))
        elif mode == "gradient":
            bg = self._random_gradient((w, h))
        elif mode == "noise":
            bg = self._random_noise((w, h))
        else:  # photo
            bg = self._random_photo((w, h))

        # Create an elliptical mask roughly where the hand usually is:
        # center-ish, with some randomness
        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)

        # Random ellipse bounds
        margin_w = int(w * 0.1)
        margin_h = int(h * 0.1)

        x0 = random.randint(0, margin_w)
        y0 = random.randint(0, margin_h)
        x1 = random.randint(int(w * 0.6), w)
        y1 = random.randint(int(h * 0.7), h)

        draw.ellipse((x0, y0, x1, y1), fill=255)

        # Slight blur of mask edges via down/up-sampling (cheap "blur")
        mask_small = mask.resize((w // 4, h // 4), resample=Image.BILINEAR)
        mask = mask_small.resize((w, h), resample=Image.BILINEAR)

        # Composite: where mask=255 → keep original (hand region),
        # where mask=0 → use background.
        composed = Image.composite(img, bg, mask)
        return composed

import random
import numpy as np
import cv2
import os
from PIL import Image

class BackgroundReplacer:
    """
    Replaces background with:
        - real backgrounds (from folder)
        - synthetic backgrounds (noise, gradients, colors)

    ALWAYS returns a valid PIL RGB image.
    """

    def __init__(self, bg_folder="data/backgrounds",
                 p=0.5,
                 synthetic_ratio=0.5,
                 feather=True):

        self.p = p
        self.synthetic_ratio = synthetic_ratio
        self.feather = feather

        self.bg_images = []
        if os.path.exists(bg_folder):
            for f in os.listdir(bg_folder):
                if f.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.bg_images.append(os.path.join(bg_folder, f))

        print(f"📸 Loaded {len(self.bg_images)} real backgrounds.")


    # ----------------------------------------------------------
    # Synthetic backgrounds
    # ----------------------------------------------------------
    def generate_synthetic(self, w, h):
        mode = random.choice(["noise", "gradient", "solid"])

        if mode == "noise":
            return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

        if mode == "solid":
            c = random.randint(40, 220)
            return np.full((h, w, 3), c, dtype=np.uint8)

        if mode == "gradient":
            x = np.linspace(0, 255, w).astype(np.uint8)
            grad = np.tile(x, (h, 1))
            return np.stack([grad, grad, grad], axis=-1)

        return np.full((h, w, 3), 128, dtype=np.uint8)


    # ----------------------------------------------------------
    # Foreground mask (NEVER returns HWC ≠ 3)
    # ----------------------------------------------------------
    def extract_mask(self, img_np):
        gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 40, 120)

        mask = cv2.dilate(edges, None, iterations=2)
        mask = cv2.GaussianBlur(mask, (25, 25), 0)

        mask = (mask > 25).astype(np.float32)

        # expand to (H,W,1)
        mask = mask[..., None]

        return mask


    # ----------------------------------------------------------
    # Main call
    # ----------------------------------------------------------
    def __call__(self, img):

        # Randomly skip augmentation
        if random.random() > self.p:
            return img

        img_np = np.array(img.convert("RGB"))
        h, w = img_np.shape[:2]

        # Pick background source
        use_synth = (random.random() < self.synthetic_ratio or len(self.bg_images) == 0)

        if use_synth:
            bg = self.generate_synthetic(w, h)
        else:
            bg_path = random.choice(self.bg_images)
            bg = cv2.imread(bg_path)
            bg = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
            bg = cv2.resize(bg, (w, h))

        # Mask
        mask = self.extract_mask(img_np)

        # Feather (optional)
        if self.feather:
            mask = cv2.GaussianBlur(mask, (31, 31), 0)

        # --- FORCE mask to 3D shape (H, W, 1) ---
        if mask.ndim == 2:
            mask = mask[:, :, None]
        elif mask.ndim == 3 and mask.shape[2] != 1:
            mask = mask[:, :, :1]   # reduce extra channels if any

        # Compose
        fg = img_np * mask
        bg = bg * (1.0 - mask)
        out = fg + bg

        # Guarantee uint8 and valid shape
        out = np.clip(out, 0, 255).astype(np.uint8)

        # Must return valid PIL.Image
        return Image.fromarray(out, mode="RGB")



# ============================================================
#  PUBLIC API: get_train_transforms / get_val_transforms
# ============================================================

def get_train_transforms(image_size=260, background_dir="data/backgrounds"):
    """
    Webcam-optimized augmentation with improved background randomization:
      - geometry
      - color & lighting
      - real + synthetic background replacement
      - PIL occlusion BEFORE ToTensor
      - tensor-level noise AFTER ToTensor
      - EfficientNet normalization
    """

    # -----------------------------
    # 1) PIL-ONLY TRANSFORMS
    # -----------------------------
    pil_transforms = [
        EnsurePIL(),                         # ensures PIL

        transforms.Resize((image_size, image_size)),

        # Geometry
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=15,
            translate=(0.15, 0.15),
            scale=(0.9, 1.1),
            shear=8
        ),

        # Background augmentation (PIL-safe)
        BackgroundReplacer(
            bg_folder=background_dir,
            p=0.55,
            synthetic_ratio=0.45,
            feather=True
        ),

        # Color / lighting (PIL)
        transforms.ColorJitter(
            brightness=0.35,
            contrast=0.35,
            saturation=0.35,
            hue=0.08
        ),

        RandomGamma(p=0.4),     # returns PIL

        RandomOcclusion(p=0.30) # returns PIL
    ]

    # -----------------------------
    # 2) TENSOR-ONLY TRANSFORMS
    # -----------------------------
    tensor_transforms = [
        transforms.ToTensor(),  # MUST be the first tensor stage

        AddGaussianNoise(p=0.4), # now guaranteed tensor→tensor

        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),

        transforms.RandomErasing(
            p=0.4,
            scale=(0.03, 0.12),
            ratio=(0.3, 3.3)
        ),
    ]

    return transforms.Compose(pil_transforms + tensor_transforms)

def get_val_transforms(image_size=260):
    """
    No augmentation on val/test. Only resize + normalize.
    """
    return transforms.Compose([
        EnsurePIL(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
