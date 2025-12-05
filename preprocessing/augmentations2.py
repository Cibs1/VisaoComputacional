# ============================================================
# augmentations2.py  —  Optimized Augmentations for EfficientNet-B2
# ============================================================

import random
import cv2
import numpy as np
import torch

from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as F


# ============================================================
#  Utility: Ensure input is a PIL image
# ============================================================

class EnsurePIL:
    """Guarantees the input is always a PIL Image."""
    def __call__(self, img):
        if isinstance(img, Image.Image):
            return img
        if torch.is_tensor(img):
            return F.to_pil_image(img.cpu())
        if isinstance(img, np.ndarray):
            return Image.fromarray(img)
        raise TypeError(f"EnsurePIL: unsupported type {type(img)}")


# ============================================================
# 1. Strong Motion Blur (reduced strength)
# ============================================================

class StrongMotionBlur:
    def __init__(self, max_kernel=25, p=0.30):
        self.max_kernel = max_kernel
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = np.array(img)
        k = random.randrange(5, self.max_kernel, 2)
        kernel = np.zeros((k, k))

        direction = random.choice(["h", "v", "diag1", "diag2"])
        if direction == "h":
            kernel[k//2, :] = 1
        elif direction == "v":
            kernel[:, k//2] = 1
        elif direction == "diag1":
            np.fill_diagonal(kernel, 1)
        else:
            np.fill_diagonal(np.fliplr(kernel), 1)

        kernel /= kernel.sum()
        blurred = cv2.filter2D(img_np, -1, kernel)
        return Image.fromarray(blurred.astype(np.uint8))


# ============================================================
# 2. Gamma Correction (reduced)
# ============================================================

class RandomGamma:
    def __init__(self, min_gamma=0.6, max_gamma=1.6, p=0.20):
        self.min_gamma = min_gamma
        self.max_gamma = max_gamma
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        gamma = random.uniform(self.min_gamma, self.max_gamma)
        arr = np.array(img).astype(np.float32) / 255.0
        arr = arr ** gamma
        arr = (arr * 255).clip(0,255).astype(np.uint8)
        return Image.fromarray(arr)


# ============================================================
# 3. Gaussian Noise (safer)
# ============================================================

class AddGaussianNoise(torch.nn.Module):
    def __init__(self, mean=0.0, std=0.03, p=0.20):
        super().__init__()
        self.mean = mean
        self.std = std
        self.p = p

    def forward(self, x):
        if random.random() > self.p:
            return x
        if isinstance(x, Image.Image):
            x = F.to_tensor(x)
        noise = torch.randn_like(x) * self.std + self.mean
        return x + noise


# ============================================================
# 4. Salt & Pepper Noise (low probability)
# ============================================================

class SaltPepperNoise(torch.nn.Module):
    def __init__(self, amount=0.002, p=0.10):
        super().__init__()
        self.amount = amount
        self.p = p

    def forward(self, x):
        if random.random() > self.p:
            return x

        # PIL → numpy
        if isinstance(x, Image.Image):
            arr = np.array(x)
            h, w = arr.shape[:2]
            num = int(self.amount * h * w)

            # pepper
            ys = np.random.randint(0, h, num)
            xs = np.random.randint(0, w, num)
            arr[ys, xs] = 0

            # salt
            ys = np.random.randint(0, h, num)
            xs = np.random.randint(0, w, num)
            arr[ys, xs] = 255

            return Image.fromarray(arr)

        # Tensor version (post-ToTensor)
        if torch.is_tensor(x):
            c, h, w = x.shape
            num = int(self.amount * h * w)
            ys = torch.randint(0, h, (num,))
            xs = torch.randint(0, w, (num,))
            out = x.clone()
            out[:, ys, xs] = 0.0
            ys = torch.randint(0, h, (num,))
            xs = torch.randint(0, w, (num,))
            out[:, ys, xs] = 1.0
            return out

        return x


# ============================================================
# 5. JPEG Compression Artifact (reduced)
# ============================================================

class RandomJPEGCompression:
    def __init__(self, min_quality=30, max_quality=70, p=0.20):
        self.min_q = min_quality
        self.max_q = max_quality
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        q = random.randint(self.min_q, self.max_q)
        arr = np.array(img)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), q]
        _, enc = cv2.imencode(".jpg", arr, encode_param)
        dec = cv2.imdecode(enc, 1)
        return Image.fromarray(dec)


# ============================================================
# 6. Random Zoom-Crop (reduced intensity)
# ============================================================

class RandomZoomCrop:
    def __init__(self, zoom_range=(0.85, 1.15), p=0.25):
        self.zoom_range = zoom_range
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        w, h = img.size
        zoom = random.uniform(*self.zoom_range)
        nw, nh = int(w*zoom), int(h*zoom)
        resized = img.resize((nw, nh), Image.BICUBIC)

        if zoom < 1:
            # pad
            new_img = Image.new("RGB", (w, h))
            new_img.paste(resized, ((w-nw)//2, (h-nh)//2))
            return new_img

        # crop
        x0 = (nw - w) // 2
        y0 = (nh - h) // 2
        return resized.crop((x0, y0, x0+w, y0+h))


# ============================================================
# 7. Elastic Distortion (weakened)
# ============================================================

class ElasticDistortion:
    def __init__(self, alpha=18, sigma=4, p=0.15):
        self.alpha = alpha
        self.sigma = sigma
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        arr = np.array(img)
        shape = arr.shape[:2]

        dx = cv2.GaussianBlur((np.random.rand(*shape)*2 - 1), (9, 9), self.sigma) * self.alpha
        dy = cv2.GaussianBlur((np.random.rand(*shape)*2 - 1), (9, 9), self.sigma) * self.alpha

        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)

        warped = cv2.remap(arr, map_x, map_y, cv2.INTER_LINEAR)
        return Image.fromarray(warped)


# ============================================================
# 8. Random Occlusion (reduced intensity)
# ============================================================

class RandomOcclusion:
    def __init__(self, p=0.20):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        arr = np.array(img)
        h, w, _ = arr.shape

        for _ in range(random.randint(1, 2)):
            x1 = random.randint(0, w//2)
            y1 = random.randint(0, h//2)
            x2 = x1 + random.randint(15, w//3)
            y2 = y1 + random.randint(15, h//3)
            color = random.randint(0, 30)
            cv2.rectangle(arr, (x1,y1), (x2,y2), (color,color,color), -1)

        return Image.fromarray(arr)


# ============================================================
# FINAL TRAINING TRANSFORM (Optimized for EfficientNet-B2)
# ============================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_train_transforms(image_size=260):
    return transforms.Compose([
        EnsurePIL(),

        transforms.Resize((image_size, image_size)),

        # Geometric
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=15,
            translate=(0.15, 0.15),
            scale=(0.85, 1.15),
            shear=8
        ),

        transforms.RandomPerspective(distortion_scale=0.20, p=0.25),

        # Photometric
        transforms.ColorJitter(
            brightness=0.30,
            contrast=0.30,
            saturation=0.30,
            hue=0.05
        ),
        RandomGamma(p=0.20),

        # Camera distortions
        StrongMotionBlur(p=0.30),
        RandomJPEGCompression(p=0.20),

        # Local distortions
        ElasticDistortion(p=0.15),
        RandomZoomCrop(p=0.25),
        RandomOcclusion(p=0.20),

        transforms.ToTensor(),

        # Tensor-level noise
        AddGaussianNoise(p=0.20),
        SaltPepperNoise(p=0.10),

        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),

        transforms.RandomErasing(p=0.30, scale=(0.05,0.15), ratio=(0.3,3.3)),
    ])


def get_val_transforms(image_size=260):
    return transforms.Compose([
        EnsurePIL(),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
