import random
import cv2
import numpy as np
import torch

from torchvision import transforms
from PIL import Image

# ---------------------------------
# Custom Transforms
# ---------------------------------

class RandomMotionBlur:
    """
    Apply a simple motion blur using a linear kernel in a random direction.
    Works on PIL Images via OpenCV.
    """
    def __init__(self, max_kernel_size=7, p=0.3):
        self.max_kernel_size = max_kernel_size
        self.p = p

    def __call__(self, img: Image.Image):
        if random.random() > self.p:
            return img

        # Convert PIL -> OpenCV (numpy)
        img_np = np.array(img)
        if img_np.ndim == 2:  # grayscale
            channels = 1
        else:
            channels = img_np.shape[2]

        k = random.randrange(3, self.max_kernel_size + 1, 2)  # odd kernel
        # Horizontal or vertical blur
        if random.random() < 0.5:
            kernel = np.zeros((k, k))
            kernel[int((k - 1) / 2), :] = np.ones(k)
        else:
            kernel = np.zeros((k, k))
            kernel[:, int((k - 1) / 2)] = np.ones(k)

        kernel = kernel / k

        if channels == 1:
            blurred = cv2.filter2D(img_np, -1, kernel)
        else:
            blurred = cv2.filter2D(img_np, -1, kernel)

        # Back to PIL
        return Image.fromarray(blurred.astype(np.uint8))


class AddGaussianNoise(torch.nn.Module):
    """
    Add Gaussian noise to a tensor image (C x H x W).
    """
    def __init__(self, mean=0.0, std=0.02, p=0.3):
        super().__init__()
        self.mean = mean
        self.std = std
        self.p = p

    def forward(self, tensor: torch.Tensor):
        if random.random() > self.p:
            return tensor
        noise = torch.randn_like(tensor) * self.std + self.mean
        return tensor + noise


# ---------------------------------
# Transform Factories
# ---------------------------------

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_train_transforms(image_size=224):
    """
    Data augmentation pipeline for training.
    Includes geometric + photometric transforms and noise modeling.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),

        # Geometric augmentations
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        #transforms.RandomPerspective(distortion_scale=0.3, p=0.3),

        # Photometric augmentations
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.05
        ),

        # Motion blur (simulating hand movement)
        #RandomMotionBlur(max_kernel_size=7, p=0.3),

        transforms.ToTensor(),

        # Gaussian noise (sensor / environment noise)
        #AddGaussianNoise(mean=0.0, std=0.02, p=0.3),

        # Normalization (standard ImageNet stats)
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),

        # Random Erasing (Cutout - occlusions, partial visibility)
        #transforms.RandomErasing(p=0.3, scale=(0.02, 0.2), ratio=(0.3, 3.3))
    ])


def get_val_transforms(image_size=224):
    """
    Validation/Test transforms: no heavy augmentation, only deterministic
    preprocessing and normalization.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
