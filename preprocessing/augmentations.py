import random
import cv2
import numpy as np
import torch

from torchvision import transforms
from torchvision.transforms import functional as F
from PIL import Image, ImageEnhance, ImageFilter

# ============================================================
#  ADVANCED CUSTOM AUGMENTATIONS FOR HAND GESTURE ROBUSTNESS
# ============================================================
class DebugShape:
    def __init__(self, name):
        self.name = name

    def __call__(self, img):
        if isinstance(img, torch.Tensor):
            print(f"[DEBUG] {self.name}: Tensor {tuple(img.shape)} dtype={img.dtype}")
        elif isinstance(img, np.ndarray):
            print(f"[DEBUG] {self.name}: ndarray {img.shape} dtype={img.dtype}")
        elif isinstance(img, Image.Image):
            print(f"[DEBUG] {self.name}: PIL {img.size} mode={img.mode}")
        else:
            print(f"[DEBUG] {self.name}: UNKNOWN type={type(img)}")
        return img


class EnsurePIL:
    """
    Guarantees the input is always a PIL Image.
    If a Tensor arrives early (due to pipeline reorder), convert it back.
    """
    def __call__(self, img):
        # Already PIL
        if isinstance(img, Image.Image):
            return img

        # Tensor → PIL
        if torch.is_tensor(img):
            return F.to_pil_image(img)

        # NumPy → PIL
        if isinstance(img, np.ndarray):
            return Image.fromarray(img)

        raise TypeError(f"EnsurePIL: unsupported type {type(img)}")


# ------------------------------------------------------------
# 1. STRONG MOTION BLUR (fast hand movement)
# ------------------------------------------------------------
class StrongMotionBlur:
    def __init__(self, max_kernel=35, p=0.5):
        self.max_kernel = max_kernel
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = np.array(img)
        k = random.randrange(7, self.max_kernel, 2)
        kernel = np.zeros((k, k))

        direction = random.choice(["h", "v", "diag1", "diag2"])

        if direction == "h":
            kernel[k // 2, :] = 1.0
        elif direction == "v":
            kernel[:, k // 2] = 1.0
        elif direction == "diag1":
            np.fill_diagonal(kernel, 1.0)
        else:
            np.fill_diagonal(np.fliplr(kernel), 1.0)

        kernel /= kernel.sum()
        blurred = cv2.filter2D(img_np, -1, kernel)

        return Image.fromarray(blurred.astype(np.uint8))


# ------------------------------------------------------------
# 2. GAMMA CORRECTION (lighting)
# ------------------------------------------------------------
class RandomGamma:
    def __init__(self, min_gamma=0.4, max_gamma=2.2, p=0.4):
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
# 3. ADD GAUSSIAN NOISE
# ------------------------------------------------------------
class AddGaussianNoise(torch.nn.Module):
    """
    Adds Gaussian noise. Accepts PIL or Tensor.
    """
    def __init__(self, mean=0.0, std=0.06, p=0.5):
        super().__init__()
        self.mean = mean
        self.std = std
        self.p = p

    def forward(self, x):
        if random.random() > self.p:
            return x

        # If input is PIL → convert to Tensor
        if isinstance(x, Image.Image):
            x = F.to_tensor(x)

        noise = torch.randn_like(x) * self.std + self.mean
        return x + noise


# ------------------------------------------------------------
# 4. SALT & PEPPER NOISE  (FIXED FOR TENSOR)
# ------------------------------------------------------------
class SaltPepperNoise(torch.nn.Module):
    """
    Salt & Pepper noise that supports both PIL Images and Tensors.

    - If input is PIL: applies S&P in numpy and returns PIL.
    - If input is Tensor (C,H,W in [0,1] or normalized): applies S&P in tensor
      space and returns a Tensor.
    """
    def __init__(self, amount=0.005, p=0.3):
        super().__init__()
        self.amount = amount
        self.p = p

    def forward(self, x):
        if random.random() > self.p:
            return x

        # Case 1: PIL image
        if isinstance(x, Image.Image):
            img_np = np.array(x)
            h, w = img_np.shape[:2]
            num = int(self.amount * h * w)

            # pepper
            ys = np.random.randint(0, h, num)
            xs = np.random.randint(0, w, num)
            img_np[ys, xs] = 0

            # salt
            ys = np.random.randint(0, h, num)
            xs = np.random.randint(0, w, num)
            img_np[ys, xs] = 255

            return Image.fromarray(img_np)

        # Case 2: Tensor (C,H,W)
        if torch.is_tensor(x):
            if x.dim() != 3:
                return x

            c, h, w = x.shape
            num = int(self.amount * h * w)

            out = x.clone()

            # pepper (set to 0)
            ys = torch.randint(0, h, (num,), device=x.device)
            xs = torch.randint(0, w, (num,), device=x.device)
            out[:, ys, xs] = 0.0

            # salt (set to 1)
            ys = torch.randint(0, h, (num,), device=x.device)
            xs = torch.randint(0, w, (num,), device=x.device)
            out[:, ys, xs] = 1.0

            return out

        # Fallback: if somehow it's numpy
        if isinstance(x, np.ndarray):
            img_np = x.copy()
            h, w = img_np.shape[:2]
            num = int(self.amount * h * w)

            ys = np.random.randint(0, h, num)
            xs = np.random.randint(0, w, num)
            img_np[ys, xs] = 0

            ys = np.random.randint(0, h, num)
            xs = np.random.randint(0, w, num)
            img_np[ys, xs] = 255

            return img_np

        # Unknown type, just return as-is
        return x


# ------------------------------------------------------------
# 5. JPEG Compression
# ------------------------------------------------------------
class RandomJPEGCompression:
    def __init__(self, min_quality=20, max_quality=60, p=0.4):
        self.min_q = min_quality
        self.max_q = max_quality
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        q = random.randint(self.min_q, self.max_q)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), q]
        img_np = np.array(img)
        _, enc = cv2.imencode(".jpg", img_np, encode_param)
        dec = cv2.imdecode(enc, 1)
        return Image.fromarray(dec)


# ------------------------------------------------------------
# 6. Random Zoom Crop
# ------------------------------------------------------------
class RandomZoomCrop:
    def __init__(self, zoom_range=(0.7, 1.3), p=0.4):
        self.zoom_range = zoom_range
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        w, h = img.size
        zoom = random.uniform(*self.zoom_range)

        nw = int(w * zoom)
        nh = int(h * zoom)

        img_resized = img.resize((nw, nh), Image.BICUBIC)

        if zoom < 1:  # zoom-out padding
            new_img = Image.new("RGB", (w, h))
            px = (w - nw) // 2
            py = (h - nh) // 2
            new_img.paste(img_resized, (px, py))
            return new_img

        # zoom-in cropping
        x0 = (nw - w) // 2
        y0 = (nh - h) // 2
        return img_resized.crop((x0, y0, x0 + w, y0 + h))


# ------------------------------------------------------------
# 7. Elastic Distortion (TP6 Spatial Filters)
# ------------------------------------------------------------
class ElasticDistortion:
    def __init__(self, alpha=35, sigma=6, p=0.25):
        self.alpha = alpha
        self.sigma = sigma
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = np.array(img)
        shape = img_np.shape[:2]

        dx = cv2.GaussianBlur(
            (np.random.rand(*shape) * 2 - 1), (17, 17), self.sigma
        ) * self.alpha
        dy = cv2.GaussianBlur(
            (np.random.rand(*shape) * 2 - 1), (17, 17), self.sigma
        ) * self.alpha

        x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)

        distorted = cv2.remap(img_np, map_x, map_y, interpolation=cv2.INTER_LINEAR)
        return Image.fromarray(distorted)


# ------------------------------------------------------------
# 8. Random Occlusion (rectangles, ellipses)
# ------------------------------------------------------------
class RandomOcclusion:
    def __init__(self, p=0.35):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = np.array(img)
        h, w, _ = img_np.shape

        for _ in range(random.randint(1, 3)):
            shape = random.choice(["rect", "ell"])

            x1 = random.randint(0, w // 2)
            y1 = random.randint(0, h // 2)
            x2 = x1 + random.randint(20, w // 2)
            y2 = y1 + random.randint(20, h // 2)

            color = random.randint(0, 50)

            if shape == "rect":
                cv2.rectangle(img_np, (x1, y1), (x2, y2), (color, color, color), -1)
            else:
                cv2.ellipse(
                    img_np,
                    ((x1 + x2) // 2, (y1 + y2) // 2),
                    ((x2 - x1) // 2, (y2 - y1) // 2),
                    0,
                    0,
                    360,
                    (color, color, color),
                    -1,
                )

        return Image.fromarray(img_np)


# ============================================================
#  MASTER TRAIN TRANSFORMS
# ============================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_train_transforms(image_size=224):
    return transforms.Compose([
        #DebugShape("initial"),
        EnsurePIL(),
        #DebugShape("after EnsurePIL"),

        transforms.Resize((image_size, image_size)),
        #DebugShape("after Resize"),

        # --- GEOMETRIC ROBUSTNESS ---
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=20,
            translate=(0.25, 0.25),
            scale=(0.75, 1.25),
            shear=12
        ),
        #DebugShape("after affine"),
        transforms.RandomPerspective(distortion_scale=0.35, p=0.4),
        #DebugShape("after perspective"),

        # --- COLOUR / LIGHTING ---
        transforms.ColorJitter(
            brightness=0.45,
            contrast=0.45,
            saturation=0.45,
            hue=0.1
        ),
        RandomGamma(p=0.4),
        #DebugShape("after ColorJitter + Gamma"),

        # --- CAMERA ARTIFACTS ---
        StrongMotionBlur(p=0.55),
        #DebugShape("after StrongMotionBlur"),
        RandomJPEGCompression(p=0.4),
        #DebugShape("after JPEG compression"),

        # Local distortions (all PIL-level)
        ElasticDistortion(p=0.25),
        #DebugShape("after Elastic"),
        RandomZoomCrop(p=0.45),
        #DebugShape("after ZoomCrop"),
        RandomOcclusion(p=0.35),
        #DebugShape("after Occlusion"),

        # Convert to tensor
        transforms.ToTensor(),

        # Tensor-level noise
        AddGaussianNoise(p=0.5),
        #DebugShape("after GaussianNoise"),
        SaltPepperNoise(p=0.35),
        #DebugShape("after SaltPepperNoise"),

        # Normalize
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        #DebugShape("after Normalize"),

        # Random Erasing (Tensor only)
        transforms.RandomErasing(
            p=0.5,
            scale=(0.05, 0.25),
            ratio=(0.3, 3.3)
        )
    ])


def get_val_transforms(image_size=224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
