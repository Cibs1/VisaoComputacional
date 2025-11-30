# inference/real_time_classifier.py

import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import mediapipe as mp
import os
import math
from collections import deque, Counter

# Load model + transforms
from training.train import create_model, DEVICE, SAVE_DIR
from preprocessing.augmentations import get_val_transforms
from controller.os_control import maximize_window, restore_window


# ------------------------------------------
# 1. Load CNN classifier with embedded class names
# ------------------------------------------
def load_classifier():
    model = create_model().to(DEVICE)
    best_model = os.path.join(SAVE_DIR, "epoch_08.pth")

    checkpoint = torch.load(best_model, map_location=DEVICE)
    model.load_state_dict(checkpoint["state_dict"])

    # Attach class names to the model
    model.class_names = checkpoint["class_names"]

    model.eval()
    print("🤖 Loaded trained gesture classifier!")
    print(f"📚 Classes loaded: {model.class_names}")
    return model


# ------------------------------------------
# 2. MediaPipe Hands
# ------------------------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)


# ------------------------------------------
# 3. Crop hand from landmarks
# ------------------------------------------
def extract_hand_crop(frame, hand_landmarks, padding_factor=1.4):
    """
    Extract a stable, properly padded, axis-aligned crop around the detected hand.
    This makes MediaPipe output match HaGRID-style inputs.
    """
    h, w, _ = frame.shape

    # Convert normalized MP coordinates → pixel coordinates
    xs = [lm.x * w for lm in hand_landmarks]
    ys = [lm.y * h for lm in hand_landmarks]

    # Compute tight bounding box
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    # Compute center + box size
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    bw = (x_max - x_min)
    bh = (y_max - y_min)

    # Make box square (HaGRID hands are generally square-cropped)
    half_size = max(bw, bh) / 2 * padding_factor

    # Final padded square box
    x1 = int(max(cx - half_size, 0))
    y1 = int(max(cy - half_size, 0))
    x2 = int(min(cx + half_size, w))
    y2 = int(min(cy + half_size, h))

    crop = frame[y1:y2, x1:x2]

    return crop

# ------------------------------------------
# 4. Predict gesture from cropped hand
# ------------------------------------------
def classify_gesture(model, crop, transform):
    if crop is None or crop.size == 0:
        return None

    img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img)
    tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(tensor)
        _, pred = outputs.max(1)
        return model.class_names[pred.item()]


# ------------------------------------------
# 5. Map gesture transitions to OS actions
# ------------------------------------------
def handle_gesture_transition(prev_gesture, current_gesture):
    """
    Map stable gesture transitions into OS actions.

    Rules:
    - fist -> palm  => maximize window
    - palm -> fist  => restore window
    """
    if prev_gesture == current_gesture or current_gesture is None:
        return

    # Closed fist -> open palm => maximize
    if prev_gesture == "fist" and current_gesture == "palm":
        print("🖐️ Transition fist -> palm → MAXIMIZE")
        maximize_window()

    # Open palm -> closed fist => restore
    if prev_gesture == "palm" and current_gesture == "fist":
        print("✊ Transition palm -> fist → RESTORE")
        restore_window()


# ------------------------------------------
# 6. Real-time loop
# ------------------------------------------
def run_real_time_classifier():
    # Temporal smoothing params
    SMOOTHING_WINDOW = 7  # number of frames to average over
    prediction_buffer = deque(maxlen=SMOOTHING_WINDOW)

    last_stable_gesture = None  # to detect transitions

    model = load_classifier()
    transform = get_val_transforms()

    cap = cv2.VideoCapture(0)
    print("🔥 Running real-time gesture classifier with OS control...")
    print("Press ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        stable_gesture = None

        if results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                # Draw landmarks (debug)
                mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

                # Extract hand crop
                lm_list = handLms.landmark
                crop = extract_hand_crop(frame, lm_list)

                # Predict gesture
                gesture = classify_gesture(model, crop, transform)

                if gesture:
                    # Add to buffer
                    prediction_buffer.append(gesture)

                    # Apply majority vote only when enough frames collected
                    if len(prediction_buffer) == SMOOTHING_WINDOW:
                        counted = Counter(prediction_buffer)
                        stable_gesture = counted.most_common(1)[0][0]

                        # Draw current stable gesture
                        cv2.putText(frame, stable_gesture, (20, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

        # If we got a new stable gesture, handle transition
        if stable_gesture is not None and stable_gesture != last_stable_gesture:
            handle_gesture_transition(last_stable_gesture, stable_gesture)
            last_stable_gesture = stable_gesture

        cv2.imshow("Real-Time Gesture Classifier + OS Control", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_real_time_classifier()
