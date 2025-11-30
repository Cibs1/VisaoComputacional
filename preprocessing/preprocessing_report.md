📘 Image Quality Assessment

To ensure robust model training and improve generalization, we implemented an image quality analysis pipeline consisting of three main evaluations: blur detection, brightness assessment, and contrast analysis. These techniques help identify problematic samples and reduce noise in the dataset.

🔍 1. Blur Detection (Laplacian Variance)

We detect blur by applying a Laplacian operator to a grayscale version of the image and computing the variance of the result.

Mathematical Definition
𝜎(lap)^2 = Var((∇^2)I)

High variance → Image is sharp

Low variance → Image is blurry (motion blur or out-of-focus)

This is a classical Computer Vision technique (TP6 – Spatial Filters), widely used in image quality assessment.

🔦 2. Brightness Measurement

Brightness is computed as the mean intensity of the grayscale image:

𝐵 = 1/N ∑ I(x,y)

This allows automatic detection of:

Underexposed images (too dark)

Overexposed images (too bright)

Thresholds are determined empirically but are consistent with lighting variations common in real-world webcam input (TP4 – Colour & Noise).

📊 3. Contrast / Histogram Spread

Contrast is measured using the standard deviation of the grayscale histogram:

Contrast = 𝜎(Hist(𝐼))

A narrow histogram (low σ) indicates low contrast, often caused by:

bad lighting

foggy camera lenses

low-dynamic-range areas

This warns us about visually ambiguous samples.

🧹 4. Automatic Image Quality Filtering

Using the three metrics above, images are flagged as:

Blurry

Too dark

Too bright

Low contrast

These samples can then be:

Removed from training

Or their influence reduced (e.g., with weighted sampling)

This significantly improves training stability and reduces model noise.

📁 Output

The module automatically generates a structured JSON report:

Number of blurry images

Number of underexposed images

Number of overexposed images

Number of low-contrast samples

Paths to affected files

This JSON can be included in the appendix of your final project.

🧠 Relation to Theoretical Classes

This preprocessing step directly relates to topics covered in your course:

TP3 – Digital Images: grayscale conversion, RGB models

TP4 – Colour & Noise: brightness, contrast, noise handling

TP6 – Spatial Filters: Laplacian operator for blur detection

TP7 – Pattern Recognition: dataset quality refinement

TP9 – Deep Learning: improving data quality → better generalization

---------------------------------------------

📊 Class Balance Analysis

The HaGRID dataset contains 35 gesture classes, with a total of more than 1 million images. However, the dataset is not uniformly distributed: some gestures contain over 46,000 samples (e.g., thumb_index), while others contain fewer than 3,000 (e.g., no_gesture).

This imbalance can significantly bias a neural network during training, causing it to:

over-predict common classes

underperform on rare gestures

fail to generalize to minority gestures in real-time use

To address these issues, several class balance analyses and correction techniques were applied.

🔢 Class Distribution

The number of images per class is computed with:

count(c) = | {𝑥 ∈ 𝐷 | 𝑦(𝑥) = 𝑐} |

A bar plot is generated to visualize imbalance across all classes.

📐 Imbalance Ratios

To quantify imbalance, we compute the ratio:

𝑟(𝑐) = (max.𝑘 count(𝑘)) / count(𝑐)

A higher 𝑟(𝑐) indicates a more severe imbalance.

These ratios are stored in class_balance_report.json.

⚖️ Balanced Sampling (WeightedRandomSampler)

Instead of removing or duplicating images, we use PyTorch’s WeightedRandomSampler, which adjusts sampling probability:

𝑤(𝑐)= 𝑁/count(𝑐)

where 𝑁 is the total number of images.

This ensures that:

each class is sampled equally during training

batch-level class frequency becomes uniform

minority classes contribute meaningfully to gradient updates

This technique is especially important given the extreme imbalance present in HaGRID.

🧠 Relation to Theoretical Classes

TP7 – Pattern Recognition: understanding distribution and bias

TP8 – Statistical Classifiers: handling unequal priors

TP9 – Deep Learning: correcting imbalance to ensure stable learning

Class balancing is crucial for model robustness, particularly when deploying gesture recognition in real-time environments, where rare gestures must be recognized reliably.

----------------------------------------------------

# 🎨 Data Augmentation

To improve generalization and robustness to real-world conditions (low resolution, varying lighting, motion, occlusions), we designed a comprehensive data augmentation pipeline for training.

Data augmentation is applied **only to the training set**, while validation and test sets use deterministic preprocessing (resize + normalization only).

---

## 1. Geometric Augmentations

### 🔁 Random Horizontal Flip

Hands can appear mirrored depending on which hand is used and camera placement. Random horizontal flip with probability \( p = 0.5 \) simulates both left and right hands without explicitly doubling the dataset size.

\[
(x, y) \rightarrow (W - x, y)
\]

where \( W \) is the image width.

### 🔄 Random Rotation

Small in-plane rotations in the range \([-10^\circ, 10^\circ]\) simulate slight tilt of the hand or camera. This prevents the model from overfitting to perfectly upright gestures.

### 📐 Random Perspective Transform

We apply `RandomPerspective` with distortion scale 0.3 and probability 0.3. This simulates changes in camera viewpoint (gesture not always perpendicular to the camera), making the model more robust to perspective distortions and non-frontal poses.

---

## 2. Photometric Augmentations

### 💡 Color Jitter (Brightness, Contrast, Saturation, Hue)

To handle different illumination conditions (indoor, outdoor, screen glow, etc.), we apply:

- brightness variation: ±30%  
- contrast variation: ±30%  
- saturation variation: ±30%  
- hue variation: ±0.05

This models variations described in **TP4 – Colour & Noise**, and reduces sensitivity to absolute intensity values.

---

## 3. Motion Blur (RandomMotionBlur)

Real gestures involve motion; low-resolution webcams often produce motion blur. To simulate this, we introduced a custom `RandomMotionBlur` transform:

- A linear kernel of odd size \( k \in \{3, 5, 7\} \) is generated
- Oriented either horizontally or vertically
- Convolved with the image using OpenCV

This approximates linear motion blur due to hand movement and camera exposure.

A blurred version is applied with probability \( p = 0.3 \), encouraging the model to still recognize gestures under realistic motion conditions.

---

## 4. Gaussian Noise

Sensor noise, compression artifacts, and low-light conditions introduce random intensity perturbations. We model this by adding zero-mean Gaussian noise:

\[
I'(x, y) = I(x, y) + \mathcal{N}(0, \sigma^2)
\]

with \( \sigma = 0.02 \) in normalized intensity space.

This is implemented as a custom `AddGaussianNoise` transform applied on the tensor representation of the image with probability \( p = 0.3 \).

---

## 5. Random Erasing (Cutout / Occlusion)

Hands are often partially occluded (by other fingers, objects, or frame boundaries). We use `RandomErasing` with probability 0.3, randomly removing small rectangular regions in the image.

This simulates:

- occluded fingers  
- cropped hands  
- partial visibility in real Kamera feeds  

This technique is similar to “Cutout” and improves robustness to missing local information.

---

## 6. Normalization

Finally, images are normalized using the standard ImageNet mean and standard deviation:

\[
I' = \frac{I - \mu}{\sigma}
\]

with:

- \( \mu = (0.485, 0.456, 0.406) \)  
- \( \sigma = (0.229, 0.224, 0.225) \)

This centers the data and stabilizes gradient-based optimization, consistent with **TP9 – Deep Learning** recommendations.

---

## 7. Validation and Test Preprocessing

For validation and test sets, **no augmentation is applied**. Only:

1. Resize to \(224 \times 224\)  
2. Conversion to tensor  
3. Normalization with ImageNet statistics  

This ensures consistent and reproducible evaluation, unaffected by stochastic perturbations.

---

## 8. Connection to Theoretical Concepts

This augmentation strategy directly leverages:

- **TP3 – Digital Images:** resampling and geometric transforms  
- **TP4 – Colour & Noise:** intensity variations, noise modeling  
- **TP6 – Spatial Filters:** blur as a convolution with linear kernels  
- **TP9 – Deep Learning:** data augmentation as a regularization method  

By modeling realistic distortions (motion, illumination, occlusion), the model is encouraged to learn **invariant features** rather than overfitting to the exact training conditions.

---------------------------------------------------

# ⚙️ Preprocessing Configuration

To maintain consistency across the entire training and evaluation pipeline, all preprocessing parameters were centralized into a dedicated module: `transform_config.py`.

This file serves as the **single source of truth** for:

### ✓ Dataset paths  
Where the HaGRID dataset and generated reports are stored.

### ✓ Image preprocessing  
- Resolution (224×224)
- Normalization constants (ImageNet mean and std)

### ✓ Data augmentation hyperparameters  
- Rotation = ±10°  
- Perspective distortion = 0.3  
- Color jitter on brightness, contrast, saturation, hue  
- Motion blur simulation (kernel up to size 7)  
- Gaussian noise (σ = 0.02)  
- Random erasing to simulate partial occlusion  

### ✓ Image quality thresholds  
- Blur threshold via Laplacian variance  
- Brightness thresholds for under/over-exposure  
- Contrast thresholds via histogram spread  

### ✓ Dataset split ratios  
- 80% training  
- 10% validation  
- 10% testing  

### ✓ Class balance strategy  
- WeightedRandomSampler  

### ✓ Random seed  
Ensures reproducibility.

By consolidating all hyperparameters and preprocessing rules into a single module, the project achieves:

- **High code maintainability**  
- **Easier experimentation**  
- **Clear documentation of all preprocessing decisions**  
- **Direct traceability to theoretical content from TP3–TP9**  

---------------------------------------------------

# 📦 Dataset Construction

After collecting the raw HaGRID dataset, a dedicated dataset builder module (`dataset_builder.py`) was used to assemble the final training, validation, and testing subsets. This module integrates all previous preprocessing stages:

- Dataset inspection  
- Image quality filtering  
- Class balance analysis  
- Dataset splitting  
- Exporting dataset metadata  

---

## 1. Loading Image Paths

All image paths and corresponding gesture labels are loaded from the dataset root directory. Folders correspond directly to class names.

---

## 2. Image Quality Filtering

Based on the results of `image_quality.py`, images determined to be:

- **blurry**  
- **underexposed**  
- **overexposed**  
- **low-contrast**  

are automatically **removed** from the dataset.  
This helps eliminate noise and improve model performance.

---

## 3. Class Balancing

The HaGRID dataset is highly imbalanced.  
Depending on project configuration (`transform_config.py`), different balancing strategies may be applied:

- `none`: no balancing  
- `oversample_minority`: duplicate samples of rare classes  
- `weighted_sampler`: applied later during DataLoader creation  

The class distribution and imbalance ratios are exported to:

preprocessing/reports/class_balance_report.json

---

## 4. Train/Validation/Test Split

A reproducible stratified split is applied using:

- **80%** training  
- **10%** validation  
- **10%** testing  

Splits are saved as JSON:

train_split.json
val_split.json
test_split.json


Each JSON entry contains:

```json
{
  "path": "/path/to/image.jpg",
  "label": "gesture_name"
}

5. Final Output

The dataset builder produces a clean, high-quality dataset ready for model training and evaluation. This step ensures:

better generalization

more stable training

reduced noise

reproducible results

This aligns directly with the methodologies taught in TP7 (Pattern Recognition) and TP8 (Statistical Classifiers).

------------------------------------------------

# 🧩 Dataloader Construction

After assembling the cleaned and split dataset, a dedicated module (`dataloader_builder.py`) was developed to convert the dataset metadata into PyTorch DataLoaders.

## 1. JSON-Based Metadata Loading
Each dataset split (train/val/test) is stored as a JSON file. This ensures reproducibility and transparency:

- `train_split.json`
- `val_split.json`
- `test_split.json`

Each entry includes:
- absolute image path
- corresponding gesture label

## 2. Custom HaGRIDDataset Class
The dataset class:
- loads images using PIL
- applies the correct transforms (augmentation or deterministic)
- converts class labels to numeric indices

## 3. Advanced Augmentation for Training
Training DataLoader applies:
- geometric augmentations  
- color jitter  
- motion blur  
- Gaussian noise  
- partial occlusion (RandomErasing)  
- ImageNet normalization  

Validation and test sets use deterministic transforms only.

## 4. Class Balancing via Weighted Sampling
If enabled, the DataLoader uses PyTorch’s `WeightedRandomSampler` to correct class imbalance dynamically:

\[
w(c) = \frac{N}{\text{count}(c)}
\]

This ensures all gesture classes contribute equally during training.

## 5. Final Output
Three ready-to-use DataLoaders are created:

- `train_loader`
- `val_loader`
- `test_loader`

These are consumed directly by the model training script.

### POST FIRST MODEL AUGMENTATION
#1. Goal of the Augmentation Module

The augmentation pipeline is designed to make the hand-gesture classifier:

-Robust to real-world variability: lighting changes, rotations, different camera positions, small jitter, etc.

-Less sensitive to overfitting: by showing the network many slightly different versions of the same gesture.

-Closer to test-time conditions: webcam images of a moving hand are rarely perfectly aligned, centered, or with ideal illumination.

Implementation-wise, all augmentations are centralized in: preprocessing/augmentations.py

and are used in the training pipeline via:

from preprocessing.augmentations import get_train_transforms, get_val_transforms

The training script and dataloader builder call these functions to build the transform pipelines for train / val / test.

#2. High-Level Overview of the Pipelines

We define two separate transform pipelines:

-get_train_transforms(image_size=224)
→ aggressive: geometric + photometric transformations, normalisation. (Some advanced transforms are implemented but currently disabled via comments.)

-get_val_transforms(image_size=224)
→ clean: resize + normalization only, no randomness.

This follows standard practice:

Strong augmentation during training to generalize, deterministic preprocessing in validation/test so metrics are stable and comparable.

#3. Custom Transforms Implemented

3.1. RandomMotionBlur (class RandomMotionBlur)

What it does

-Simulates motion blur by convolving the image with a 1D line kernel (horizontal or vertical).

-Kernel size k is chosen randomly among odd values between 3 and max_kernel_size.

-Blur is applied with probability p (currently implemented but commented out in the training pipeline).

How it’s done

1-Convert PIL image → NumPy array (OpenCV-compatible).

2-Build a kernel that is all zeros except one line of ones:

  -Horizontal motion: ones on the central row.

  -Vertical motion: ones on the central column.

3-Normalize kernel by k and apply cv2.filter2D.

4-Convert back to PIL.

Why (link to theory)

-Connects to TP6 – Spatial Filters and TP3 – Digital Images where convolution and blurring are studied.

-Real webcam input often has motion blur when the user moves the hand quickly. If the network only sees sharp images, performance drops on blurred frames.

-By training with blur, the model learns more stable features that tolerate slight loss of detail.

3.2. AddGaussianNoise (class AddGaussianNoise(torch.nn.Module))
What it does

-Adds Gaussian noise directly to the tensor after conversion from PIL.

-Randomly applied with probability p (currently implemented but commented out in the train pipeline).

How it’s done

1-Receives a tensor x of shape (C, H, W).

2-With probability p, samples noise ~ N(mean, std²) with the same shape as x.

3-Returns x + noise.

Why (link to theory)

-Corresponds to sensor noise modelling, as studied in TP4 – Colour & Noise.

-Webcams and low-light environments produce noisy images; adding noise in training makes the network robust to low SNR conditions.

-Helps prevent the model from relying on tiny subtle patterns and instead forces it to learn more global, stable features.

#4. The Training Transform Pipeline: get_train_transforms
4.1. transforms.Resize((image_size, image_size))
Resizes every image to a fixed resolution 224×224.
WHY:
-Matches the expected input size for MobileNetV2 (and many other ImageNet models).

-Simplifies the network architecture (no need for dynamic spatial pooling).

-Connects to TP3 – Digital Images: resampling and interpolation.

4.2. transforms.RandomHorizontalFlip(p=0.5)
With probability 0.5, flips the image left-right.
WHY:
-Many gestures are left-right symmetric or can be performed with either hand.

-In real usage, the hand can appear on the left or right side of the webcam; flipping prevents the model from overfitting to “hand on right side only”.

-In pattern recognition terms (TP7 / TP8), this increases intra-class diversity, improving generalization.

4.3. transforms.RandomRotation(degrees=10)
Rotates the image by a random angle in [-10°, 10°].
WHY:
-Camera placement or how the user holds the hand can slightly tilt the gesture.

-If the model only sees perfectly aligned hands, it performs poorly when the user leans or rotates the wrist.

-This makes the decision boundary more stable to small orientation changes.

4.4. transforms.RandomPerspective
Applies a random perspective distortion, simulating viewing the hand at an angle.
Why

-Links to projective geometry and perspective distortion (covered in image formation / digital images).

-Makes the model robust to different camera viewpoints (not only front-facing).

-Currently commented out to keep training more stable while debugging; can be enabled once the pipeline is fully stable.

4.5. transforms.ColorJitter(...)
Randomly changes:

-brightness (overall intensity)
-contrast (spread of intensities)
-saturation (colour strength)
-hue (colour tone)

WHY:
-Directly related to TP4 – Colour & Noise: changes in illumination, white balance, camera sensor characteristics.

-Real-world lighting is not constant: sunny, cloudy, indoor yellowish light, shadows.

-If the model only sees “ideal lab lighting” images, it fails under darker/warmer/colder illumination.

-Jittering colour statistics forces the model to rely less on absolute pixel values and more on shape and relative patterns (fingers vs background).

4.6. RandomMotionBlur(...)
Adds motion blur in a random horizontal or vertical direction.
WHY
-Simulates fast hand movements when switching gestures.

-Connects to TP6 – Spatial Filters.

-Particularly important for this project because the user is expected to move the hand to change between gestures (e.g., fist → palm).

-Currently commented to simplify debugging / training time; can be re-enabled for a more aggressive “motion-robust” model.

4.7. transforms.ToTensor()
Converts the PIL image in range [0, 255] → PyTorch tensor in [0, 1].
WHY:
-Required for feeding images into PyTorch.
-Normalizes scale and shape (H, W, C) → (C, H, W).

4.8. AddGaussianNoise(...) 
Adds per-pixel Gaussian noise to the tensor.
WHY:
-Simulates sensor noise and low-light conditions.
-Encourages robustness against tiny perturbations.

4.9. transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
Shifts and scales each channel:
x' = (x−μ​)/σ
where μ, σ are the ImageNet statistics for R, G, B.

Why

-Matches the normalization used to train the pretrained MobileNetV2 backbone.

-Speeds convergence and stabilizes training (link to TP9 – Deep Learning: input standardization).

4.10. transforms.RandomErasing(...)
Randomly removes a rectangular patch (fills with random noise or constant).
WHY:
-Simulates occlusions (e.g., hand partially out of frame, object in front).

-Forces the model to use all available features, not just a small discriminative region.

-Connects to data augmentation & regularization (deep learning theory, dropout-like effect in input space).

#5. Validation / Test Pipeline: get_val_transforms
Resize → ToTensor → Normalize only.
Why

-We want validation and test to reflect real model performance on a fixed distribution.

-No random augmentations here:
  -Makes metrics reproducible.
  -Simplifies debugging: if validation fluctuates too much, it’s hard to tell if the model improved or the augmentation just changed.

This follows the classical train/val/test design you see in TP9 – Deep Learning and standard CV practice.

6. How This Integrates with the Dataloader
In preprocessing/dataloader_builder.py:
For training:
train_ds = HaGRIDDataset(
    entries=train_entries,
    transform=get_train_transforms(IMAGE_SIZE)
)

For validation/test:
val_ds = HaGRIDDataset(
    entries=val_entries,
    transform=get_val_transforms(IMAGE_SIZE)
)

test_ds = HaGRIDDataset(
    entries=test_entries,
    transform=get_val_transforms(IMAGE_SIZE)
)

-Every __getitem__ call on train_ds applies the full augmentation pipeline.
-Every __getitem__ call on val_ds / test_ds applies only resize + normalize.

This is exactly what we want:
-Training sees many different versions of each base image.
-Validation/test see a clean, stable version (same each epoch).