📘 Real-Time Hand Gesture Inference System

This section describes the real-time gesture recognition pipeline used to operate the OS through hand gestures. The system combines MediaPipe hand tracking, deep-learning–based gesture classification, image preprocessing, and temporal smoothing to produce stable, reliable predictions in live video.

The architecture was designed to be modular, efficient, and aligned with the theoretical concepts covered in the course.

🏗 1. System Architecture Overview

The full pipeline operates frame-by-frame as follows:

[ Webcam Frame ]
        |
        v
[ MediaPipe Hand Tracking ]
        |
        v
[ Bounding Box Extraction ]
        |
        v
[ Crop Hand Region ]
        |
        v
[ Resize → Normalize → Tensor ]
        |
        v
[ CNN Classifier (MobileNetV2) ]
        |
        v
[ Raw Prediction ]
        |
        v
[ Temporal Smoothing (Sliding Window) ]
        |
        v
[ Stable Gesture Output ]

This multi-stage design ensures that gestures remain accurate even under movement, blur, low resolution, or partial occlusion.

🧠 2. Model Loading (with Embedded Class Names)

A major improvement in this project is saving not only the model weights but also the class names used during training inside the checkpoint file.

During training:

torch.save({
    "state_dict": model.state_dict(),
    "class_names": class_names
}, save_path)

During inference:

checkpoint = torch.load(best_model)
model.load_state_dict(checkpoint["state_dict"])
model.class_names = checkpoint["class_names"]

✔ Why this matters

Prevents mismatch between training and inference class order

Makes the model self-contained (no external files needed)

Ensures portability and reproducibility

Matches industry-standard ML practices

This corresponds to TP9 – Deep Learning (model serialization and inference).

✋ 3. Hand Detection with MediaPipe

MediaPipe Hands is used for robust, real-time hand landmark extraction:

results = hands.process(img_rgb)

If a hand is detected, MediaPipe returns 21 3D landmarks, which are used to estimate the bounding box around the hand.

✔ Why MediaPipe?

Runs in real time

Very accurate for hand detection

Works with low-resolution webcams

Reduces the load on the CNN (only classify the crop)

This fittingly aligns with TP11 – Object Detection Using Deep Learning, as MediaPipe acts like a lightweight detector.

✂️ 4. Hand Cropping

From the landmarks, we compute:

minimum x

maximum x

minimum y

maximum y

Then crop around the hand with padding:

crop = frame[y_min:y_max, x_min:x_max]

✔ Why cropping?

Speeds up CNN inference

Removes irrelevant background

Improves classification accuracy

Model focuses only on the hand region

🎨 5. Preprocessing & Normalization

Before feeding the crop into the CNN, we apply the same preprocessing as during training:

tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

This includes:

Resize to 224×224

Convert to tensor

Normalize using ImageNet mean/std

Matching inference preprocessing with training preprocessing is mandatory for correct CNN behavior.

🧠 6. CNN Gesture Classification

We use MobileNetV2 pretrained on ImageNet, fine-tuned for 35 hand gesture classes.
Inference:

outputs = model(tensor)
_, pred = outputs.max(1)
gesture = model.class_names[pred.item()]

The model outputs one of the gesture names learned from the HaGRID dataset.

# 7  🧼 Temporal Smoothing for Real-Time Gesture Classification

Real-time gesture recognition from a webcam introduces natural noise due to:

- motion blur  
- rapid hand movements  
- intermittent mis-detections  
- lighting variations  
- fast changes between frames  

Using a single CNN prediction per frame often results in **unstable, flickering predictions**. This is unacceptable for an OS-control interface, where accidental misclassification may trigger unintended actions such as window maximization or cursor movement.

To solve this, we implemented a **temporal smoothing algorithm** using a sliding window of recent predictions.

---

## 🔎 Why Temporal Smoothing?

Without smoothing:

- A single noisy frame can misclassify a gesture  
- Flickering occurs between similar gestures  
- OS actions may trigger unintentionally  
- Cursor control becomes unstable  
- Hand motion produces classification spikes  

Temporal smoothing eliminates these issues by combining predictions across several frames.

---

## 🧠 Method Overview

We maintain a buffer of the **last N predictions** (typically N = 7):

\[
B = [g_{t-N+1}, \ldots, g_{t}]
\]

Then apply **majority voting**:

\[
\hat{g_t} = \operatorname{mode}(B)
\]

Only when the buffer is full do we output the **stable gesture**.

---

## 🧰 Implementation Details

A fixed-length `deque` stores the latest predictions:

```python
prediction_buffer = deque(maxlen=7)

Each new frame:

Add current prediction to buffer

If buffer is full, compute Counter(buffer).most_common(1)

Output the most frequent recent gesture

This removes transient misclassifications.

🎯 Benefits
✔ Highly stable gesture prediction

Even with motion blur or partial occlusion.

✔ Eliminates flickering

Ensures a safe and user-friendly experience.

✔ Reduces false positives

Random mispredictions no longer trigger OS actions.

✔ Professional-grade robustness

Used in VR/AR gesture systems and robotics.

🧩 Relation to Course Topics

This upgrade uses concepts from:

TP7 Pattern Recognition → voting schemes, ambiguity resolution

TP8 Statistical Classifiers → smoothing, temporal priors

TP9 Deep Learning → stabilizing neural outputs

TP11 Object Detection → real-time noise management

It shows understanding beyond basic CNN inference, improving the reliability of a real-time CV system.

🧩 Relation to Course Topics

This upgrade uses concepts from:

TP7 Pattern Recognition → voting schemes, ambiguity resolution

TP8 Statistical Classifiers → smoothing, temporal priors

TP9 Deep Learning → stabilizing neural outputs

TP11 Object Detection → real-time noise management

It shows understanding beyond basic CNN inference, improving the reliability of a real-time CV system.

📷 8. Visualization in Real Time

The stable gesture is displayed over the video:

cv2.putText(frame, stable_gesture, …)

This allows the user to see exactly what the system understood.

🎯 9. Complete Code Used in Inference

The provided script contains the following modules:

model loading

MediaPipe hand detection

crop extraction

transformation pipeline

CNN inference

temporal smoothing

on-screen visualization

This modular design makes it easy to:

integrate OS-level actions

add additional gesture behaviors

extend the system to multi-hand control

🔬 10. Theoretical Connections

This real-time inference pipeline touches many course modules:

Module	Relation
TP3 Digital Images	Image resizing, color conversion
TP4 Colour & Noise	Handling blur + unstable video frames
TP6 Spatial Filters	Landmark detection smoothing
TP7 Pattern Recognition	Majority voting across frames
TP8 Statistical Classifiers	Prediction reliability & per-class behavior
TP9 Deep Learning	CNN inference pipeline
TP11 Object Detection	MediaPipe hand box extraction

Including this explanation in your report shows deep understanding.

📝 11. Full Real-Time Inference Summary for Report

This system:

Detects the hand

Crops the hand region

Preprocesses the input

Classifies with a deep CNN

Applies temporal smoothing

Outputs reliable, stable gesture labels

This creates a foundation for:

cursor control

window management

gesture-based commands

future OS automation

And is the core of your final semester project demonstration.

# 🖱 Gesture-Based OS Control Integration

To connect the vision pipeline with actual system control, we mapped **high-level gestures** produced by the CNN to **window management actions**.

## 1. Stable Gesture Transitions

Instead of triggering OS actions based on a single frame, we use:

- CNN predictions per frame  
- temporal smoothing using a 7-frame sliding window  
- majority voting for a **stable gesture**  
- a state machine based on **gesture transitions**

Let:
- \( G_{t-1} \) = previous stable gesture  
- \( G_t \) = current stable gesture  

We only trigger actions when \( G_t \neq G_{t-1} \) (edge-based behavior).

## 2. Mapping to OS Actions

Using HaGRID’s gesture labels (`"fist"`, `"palm"`), we defined:

- `fist → palm` → **maximize active window**  
- `palm → fist` → **restore active window**  

This behavior matches an intuitive UX:

- make a fist, then open the hand → “expand / maximize”  
- open hand, then close to a fist → “restore / go back”

## 3. Implementation

A dedicated function `handle_gesture_transition(prev_gesture, current_gesture)` encapsulates this mapping, calling OS-level functions defined in `controller/os_control.py`:

- `maximize_window()`  
- `restore_window()`  

These internally use `pygetwindow` and `pyautogui` to send window-management shortcuts to the OS.

## 4. Safety and Stability

Because actions are triggered only on **stable transitions**, the system:

- avoids accidental maximization/minimization due to noise  
- remains robust in low-resolution or high-motion conditions  
- behaves consistently during the final demo  

This bridges the gap between the **Computer Vision model** and a **practical human-computer interaction system**.
