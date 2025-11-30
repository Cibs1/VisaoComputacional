# inference/real_time_test.py

"""
Real-time hand gesture recognition using webcam.
"""

import os
import sys
import argparse
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
from collections import deque
import time
from controller.os_control import maximize_window, restore_window

# ----------------------------------------------------------
# FIX: Add project root to sys.path (Autodetect)
# ----------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

# Now these imports work:
# from training.train import create_model, DEVICE, SAVE_DIR
# from preprocessing.transform_config import REPORT_DIR


# ---------------------------------------
# MODEL CREATION
# ---------------------------------------
def create_model(num_classes):
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(model.last_channel, num_classes)
    )
    return model


# ---------------------------------------
# IMAGE PREPROCESSING
# ---------------------------------------
def get_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# ---------------------------------------
# LOAD MODEL
# ---------------------------------------
def load_model(checkpoint_path, device):
    print(f"📂 Loading checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint["class_names"]

    model = create_model(len(class_names)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    print(f"✅ Model loaded!")
    print(f"   Classes: {len(class_names)}")
    print(f"   Gestures: {', '.join(class_names)}\n")

    return model, class_names


# ---------------------------------------
# SMOOTH PREDICTIONS
# ---------------------------------------
class PredictionSmoother:
    def __init__(self, window_size=5):
        self.window = deque(maxlen=window_size)

    def add(self, pred):
        self.window.append(pred)

    def get_smooth_prediction(self):
        if not self.window:
            return None
        return max(set(self.window), key=self.window.count)

    def get_confidence(self, prediction):
        if not self.window:
            return 0.0
        return self.window.count(prediction) / len(self.window)


# ---------------------------------------
# DRAW UI
# ---------------------------------------
def draw_ui(frame, gesture, confidence, fps, show_stats=True):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    gesture_text = gesture if gesture else "No prediction"
    color = (0, 255, 0) if confidence > 0.6 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)

    cv2.putText(frame, gesture_text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    bar_width = int(300 * confidence)
    cv2.rectangle(frame, (20, 70), (320, 90), (50, 50, 50), -1)
    cv2.rectangle(frame, (20, 70), (20 + bar_width, 90), color, -1)
    cv2.putText(frame, f"{confidence*100:.0f}%", (330, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if show_stats:
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit | 's' for stats", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return frame


# ---------------------------------------
# MAIN LOOP
# ---------------------------------------
def run_realtime_inference(checkpoint_path, camera_id=0):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️ Using device: {device}")

    model, class_names = load_model(checkpoint_path, device)
    transform = get_transform()
    smoother = PredictionSmoother(window_size=7)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("❌ Cannot open camera!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    print("🎥 Starting inference...")

    fps_counter = deque(maxlen=30)
    show_stats = True

    # Initialize gesture state for OS control
    last_gesture = None
    window_is_maximized = False

    while True:
        start = time.time()

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Inference
        input_tensor = transform(frame).unsqueeze(0).to(device)

        with torch.no_grad():
            out = model(input_tensor)
            probs = torch.softmax(out, dim=1)
            conf, pred = probs.max(1)

        smoother.add(pred.item())
        smooth_pred = smoother.get_smooth_prediction()
        smooth_conf = smoother.get_confidence(smooth_pred)

        gesture = class_names[smooth_pred] if smooth_pred is not None else None

        # --- HAND GESTURE → OS CONTROL LOGIC ---
        if gesture is not None:
            if last_gesture is not None and gesture != last_gesture:

                # FIST -> PALM = maximize
                if last_gesture == "fist" and gesture == "palm":
                    if not window_is_maximized:
                        print("🖐️ Transition fist → palm → MAXIMIZE window")
                        maximize_window()
                        window_is_maximized = True

                # PALM -> FIST = restore
                if last_gesture == "palm" and gesture == "fist":
                    if window_is_maximized:
                        print("✊ Transition palm → fist → RESTORE window")
                        restore_window()
                        window_is_maximized = False

            last_gesture = gesture

        fps = 1.0 / (time.time() - start)
        fps_counter.append(fps)

        frame = draw_ui(frame, gesture, smooth_conf, np.mean(fps_counter), show_stats)

        cv2.imshow("Gesture Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        if key == ord('s'):
            show_stats = not show_stats

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------
# MAIN ENTRY
# ---------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        return

    run_realtime_inference(args.checkpoint, args.camera)


if __name__ == "__main__":
    main()
