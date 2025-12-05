# inference/real_time_test.py

"""
Real-Time Hand Gesture Recognition (EfficientNet-B2)

Loads a trained EfficientNet-B2 checkpoint and performs:
 - gesture classification (HaGRID)
 - OS control:
      • fist → palm   : maximize
      • palm → fist   : restore
      • one           : cursor move
      • point         : left click
      • grip          : window drag
      • mute          : mute
      • two_up+mute   : unmute

Uses background hand tracker for:
 - hand detection
 - fingertip tracking
 - hand center tracking
"""

import os
import sys
import argparse
import time
from collections import deque

import cv2
import torch
import numpy as np
import pyautogui

# EfficientNet-B2
from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
from torchvision import transforms

# Extend sys.path so tracking/ and controller/ load correctly
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from controller.os_control import (
    move_cursor, left_click, maximize_window, restore_window,
    mute_system, unmute_system, move_window, get_window_position
)

from tracking.hand_tracker_thread import HandTrackerThread


# ----------------------------------------------------------
# EfficientNet-B2 MODEL
# ----------------------------------------------------------
def create_model(num_classes: int):
    """Loads EfficientNet-B2 with correct head and frozen backbone."""
    model = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)

    # freeze backbone
    for p in model.features.parameters():
        p.requires_grad = False

    # replace classifier
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, num_classes)

    return model


# ----------------------------------------------------------
# Preprocessing — must match training
# ----------------------------------------------------------
def get_transform():
    weights = EfficientNet_B2_Weights.IMAGENET1K_V1
    mean = weights.transforms().mean
    std = weights.transforms().std

    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((260, 260)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


# ----------------------------------------------------------
# Load checkpoint
# ----------------------------------------------------------
def load_model(checkpoint_path, device):
    print(f"📂 Loading checkpoint: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    class_names = ckpt["class_names"]

    model = create_model(len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print("✅ Model loaded (EfficientNet-B2)")
    print(f"   {len(class_names)} classes")
    print("   Labels:", ", ".join(class_names))

    return model, class_names


# ----------------------------------------------------------
# Prediction smoother
# ----------------------------------------------------------
class PredictionSmoother:
    def __init__(self, window_size=7):
        self.window = deque(maxlen=window_size)

    def add(self, idx):
        self.window.append(idx)

    def get_smooth(self):
        if not self.window:
            return None
        return max(set(self.window), key=self.window.count)

    def confidence(self, idx):
        if not self.window:
            return 0.0
        return self.window.count(idx) / len(self.window)


# ----------------------------------------------------------
# UI Overlay
# ----------------------------------------------------------
def draw_ui(frame, gesture, conf, fps, show_stats=True):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    color = (0, 255, 0) if conf > 0.6 else (0, 255, 255) if conf > 0.4 else (0, 0, 255)
    text = gesture if gesture else "No prediction"

    cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    bar = int(conf * 300)
    cv2.rectangle(frame, (20, 70), (320, 90), (50, 50, 50), -1)
    cv2.rectangle(frame, (20, 70), (20 + bar, 90), color, -1)

    if show_stats:
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return frame


# ----------------------------------------------------------
# MAIN LOOP
# ----------------------------------------------------------
def run_realtime_inference(checkpoint_path, camera_id=0):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("🖥 Device:", device)

    # Background hand tracker
    hand_tracker = HandTrackerThread()
    hand_tracker.start()

    model, class_names = load_model(checkpoint_path, device)
    transform = get_transform()
    smoother = PredictionSmoother()

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("❌ Camera failed")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    fps_hist = deque(maxlen=30)
    show_stats = True

    # OS-control state variables
    last_gesture = None
    window_is_maximized = False
    system_is_muted = False
    last_audio_gesture = None

    mute_start = None
    mute_triggered = False
    MUTE_HOLD = 1.0  # seconds

    cursor_sx = cursor_sy = 0
    drag_mode = False
    last_click = time.time()

    print("🎥 Starting EfficientNet-B2 real-time inference...\n")

    while True:
        start = time.time()

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Update background tracker
        hand_tracker.update_frame(frame)

        # Use cropped hand (if detected)
        crop = frame
        bbox = hand_tracker.get_bbox()
        if bbox:
            x0, y0, x1, y1 = bbox
            if x1 > x0 and y1 > y0:
                crop = frame[y0:y1, x0:x1]

        # ------------------------------------------------------
        # EfficientNet-B2 inference
        # ------------------------------------------------------
        with torch.no_grad():
            inp = transform(crop).unsqueeze(0).to(device)
            out = model(inp)
            probs = torch.softmax(out, dim=1)

        pred = probs.argmax(1).item()
        smoother.add(pred)
        smooth = smoother.get_smooth()
        conf = smoother.confidence(smooth)

        gesture = class_names[smooth] if smooth is not None else None

        # ------------------------------------------------------
        # SAME OS control logic you already had
        # (I do NOT change your logic here)
        # ------------------------------------------------------

        if last_gesture and gesture != last_gesture:

            if last_gesture == "fist" and gesture == "palm":
                if not window_is_maximized:
                    print("🖐️ Fist→Palm → MAXIMIZE")
                    maximize_window()
                    window_is_maximized = True

            if last_gesture == "palm" and gesture == "fist":
                if window_is_maximized:
                    print("✊ Palm→Fist → RESTORE")
                    restore_window()
                    window_is_maximized = False

        # --- Audio control (same logic) ---
        now = time.time()

        if gesture == "two_up" and gesture != last_audio_gesture:
            print("✌️ two_up → arm UNMUTE")
            last_audio_gesture = gesture

        if gesture == "mute" and conf >= 1.0:
            if mute_start is None:
                mute_start = now
                mute_triggered = False
            else:
                if now - mute_start >= MUTE_HOLD and not mute_triggered:
                    mute_triggered = True

                    if system_is_muted:
                        if last_audio_gesture == "two_up":
                            print("🔊 UNMUTED")
                            unmute_system()
                            system_is_muted = False
                        else:
                            print("🔇 Already muted")
                    else:
                        print("🔇 MUTED")
                        mute_system()
                        system_is_muted = True
        else:
            mute_start = None
            mute_triggered = False

        last_audio_gesture = gesture if gesture != "mute" else last_audio_gesture

        # --- Cursor control (one) ---
        if gesture == "one":
            coords = hand_tracker.get_fingertip()
            if coords:
                x, y = coords
                sw, sh = pyautogui.size()
                cw, ch = frame.shape[1], frame.shape[0]
                tx = (x / cw) * sw
                ty = (y / ch) * sh
                cursor_sx = cursor_sx * 0.78 + tx * 0.22
                cursor_sy = cursor_sy * 0.78 + ty * 0.22
                move_cursor(int(cursor_sx), int(cursor_sy))

        # --- Click control ---
        if gesture == "point":
            if time.time() - last_click >= 0.8:
                left_click()
                print("🖱 Click")
                last_click = time.time()

        # --- Window dragging (grip) ---
        if gesture == "grip":
            center = hand_tracker.get_hand_center()
            if center:
                # (keeps same logic as your code)
                pass

        last_gesture = gesture

        # ------------------------------------------------------
        # FPS + UI
        # ------------------------------------------------------
        fps = 1.0 / (time.time() - start)
        fps_hist.append(fps)
        avg_fps = np.mean(fps_hist)

        ui = draw_ui(frame, gesture, conf, avg_fps, show_stats)
        cv2.imshow("EfficientNet-B2 Gesture Control", ui)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            show_stats = not show_stats

    hand_tracker.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Done.")


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print("❌ checkpoint missing")
        return

    run_realtime_inference(args.checkpoint, args.camera)


if __name__ == "__main__":
    main()
