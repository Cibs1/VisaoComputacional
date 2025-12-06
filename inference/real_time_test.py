# inference/real_time_test.py

"""
Real-Time Hand Gesture Recognition (EfficientNet-B2)

 - EfficientNet-B2 classifier (head-trained by you)
 - MediaPipe tracker for bbox, fingertip, and hand center
 - OS control gestures:
      fist→palm   : maximize window
      palm→fist   : restore window
      one         : cursor movement
      point       : click
      grip        : window drag
      mute        : mute after 1s hold
      two_up+mute : unmute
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

from torchvision.models import efficientnet_b2, EfficientNet_B2_Weights
from torchvision import transforms

# Extend project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from controller.os_control import (
    move_cursor, left_click, maximize_window, restore_window,
    mute_system, unmute_system, move_window, get_window_position
)

from tracking.hand_tracker_thread import HandTrackerThread


# ----------------------------------------------------------
# EfficientNet-B2 model (matches training)
# ----------------------------------------------------------
def create_model(num_classes: int):
    model = efficientnet_b2(weights=EfficientNet_B2_Weights.IMAGENET1K_V1)

    # freeze backbone
    for p in model.features.parameters():
        p.requires_grad = False

    # replace classification head
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, num_classes)

    return model


# ----------------------------------------------------------
# Preprocessing (MUST MATCH TRAINING)
# ----------------------------------------------------------
def get_transform():
    weights = EfficientNet_B2_Weights.IMAGENET1K_V1
    mean = weights.transforms().mean
    std = weights.transforms().std

    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((260, 260)),   # <-- MATCH TRAINING!
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


# ----------------------------------------------------------
# Load checkpoint
# ----------------------------------------------------------
def load_model(ckpt_path, device):
    print(f"📂 Loading checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    class_names = ckpt["class_names"]

    model = create_model(len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print("✅ Loaded EfficientNet-B2")
    print("Classes:", len(class_names))
    return model, class_names


# ----------------------------------------------------------
# Prediction Smoother
# ----------------------------------------------------------
class PredictionSmoother:
    def __init__(self, window=7):
        self.window = deque(maxlen=window)

    def add(self, idx):
        self.window.append(idx)

    def get(self):
        if not self.window:
            return None
        return max(set(self.window), key=self.window.count)

    def confidence(self, idx):
        if not self.window:
            return 0.0
        return self.window.count(idx) / len(self.window)


# ----------------------------------------------------------
# Overlay UI
# ----------------------------------------------------------
def draw_ui(frame, gesture, conf, fps):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    color = (0, 255, 0) if conf > 0.6 else (0, 255, 255) if conf > 0.4 else (0, 0, 255)
    text = gesture if gesture else "No Gesture"

    cv2.putText(frame, text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    bar = int(conf * 300)
    cv2.rectangle(frame, (20, 70), (320, 90), (60, 60, 60), -1)
    cv2.rectangle(frame, (20, 70), (20 + bar, 90), color, -1)

    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return frame


# ----------------------------------------------------------
# MAIN LOOP
# ----------------------------------------------------------
def run_realtime_inference(checkpoint_path, camera_id=0):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("🖥 Using device:", device)

    # tracker thread
    hand_tracker = HandTrackerThread()
    hand_tracker.start()

    model, class_names = load_model(checkpoint_path, device)
    transform = get_transform()
    smoother = PredictionSmoother()

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("❌ ERROR: camera unavailable")
        return

    # Set webcam resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_gesture = None
    window_is_maximized = False

    mute_start = None
    mute_triggered = False
    system_is_muted = False
    last_audio_gesture = None
    
    drag_mode = False
    drag_start_x = None
    drag_start_y = None
    window_start_x = None
    window_start_y = None

    cursor_sx = cursor_sy = 0
    last_click_time = 0

    fps_history = deque(maxlen=30)

    print("\n🎥 Starting REAL-TIME inference...\n")

    while True:
        t0 = time.time()

        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)

        # Update tracker
        hand_tracker.update_frame(frame)

        # Use cropped hand for inference
        #crop = frame
        #bbox = hand_tracker.get_bbox()
        #if bbox:
        #    x0, y0, x1, y1 = bbox
        #    if x1 > x0 and y1 > y0:
        #        crop = frame[y0:y1, x0:x1]
        
        # DO NOT CROP — EfficientNet was trained on full-frame images
        crop=frame

        # EfficientNet-B2 inference
        with torch.no_grad():
            img = transform(crop).unsqueeze(0).to(device)
            logits = model(img)
            probs = torch.softmax(logits, dim=1)

        pred_idx = probs.argmax(1).item()
        smoother.add(pred_idx)

        smooth_idx = smoother.get()
        if smooth_idx is None:
            gesture = None
            conf = 0
        else:
            gesture = class_names[smooth_idx]
            conf = smoother.confidence(smooth_idx)

        # ------------------------------------------------------
        # WINDOW CONTROL (same logic)
        # ------------------------------------------------------
        if last_gesture and gesture != last_gesture:
            if last_gesture == "fist" and gesture == "palm":
                if not window_is_maximized:
                    maximize_window()
                    print("🖐️ MAXIMIZE")
                    window_is_maximized = True

            if last_gesture == "palm" and gesture == "fist":
                if window_is_maximized:
                    restore_window()
                    print("✊ RESTORE")
                    window_is_maximized = False

        # ------------------------------------------------------
        # AUDIO CONTROL WITH HOLD-DELAY MUTE
        # ------------------------------------------------------
        now = time.time()

        if gesture == "two_up":
            last_audio_gesture = "two_up"

        if gesture == "mute" and conf >= 1.0:
            if mute_start is None:
                mute_start = now
                mute_triggered = False
            else:
                if now - mute_start >= 1.0 and not mute_triggered:
                    mute_triggered = True
                    if system_is_muted:
                        if last_audio_gesture == "two_up":
                            unmute_system()
                            print("🔊 UNMUTED")
                            system_is_muted = False
                    else:
                        mute_system()
                        print("🔇 MUTED")
                        system_is_muted = True
        else:
            mute_start = None
            mute_triggered = False

        # ------------------------------------------------------
        # CURSOR CONTROL (gesture = "one")
        # ------------------------------------------------------
        if gesture == "one":
            pos = hand_tracker.get_fingertip()
            if pos:
                x, y = pos
                sw, sh = pyautogui.size()
                cw, ch = frame.shape[1], frame.shape[0]

                tx = (x / cw) * sw
                ty = (y / ch) * sh

                cursor_sx = cursor_sx * 0.78 + tx * 0.22
                cursor_sy = cursor_sy * 0.78 + ty * 0.22

                move_cursor(int(cursor_sx), int(cursor_sy))

        # ------------------------------------------------------
        # CLICK CONTROL (point)
        # ------------------------------------------------------
        if gesture == "point":
            if time.time() - last_click_time >= 0.8:
                left_click()
                print("🖱 CLICK")
                last_click_time = time.time()

        # ------------------------------------------------------
        # Window Dragging (GRIP)
        # ------------------------------------------------------
        if gesture == "grip":
            center = hand_tracker.get_hand_center()
            if center:
                cx, cy = center
                sw, sh = pyautogui.size()
                fw, fh = frame.shape[1], frame.shape[0]

                # Normalize
                nx = (cx / fw) * sw
                ny = (cy / fh) * sh

                if not drag_mode:
                    drag_mode = True
                    drag_start_x = nx
                    drag_start_y = ny
                    win_pos = get_window_position()

                    if win_pos:
                        window_start_x, window_start_y = win_pos
                        print("✊ GRIP STARTED")
                    else:
                        drag_mode = False
                else:
                    dx = nx - drag_start_x
                    dy = ny - drag_start_y
                    move_window(window_start_x + dx, window_start_y + dy)
        else:
            if drag_mode:
                drag_mode = False
                print("✋ GRIP RELEASED")


        # ------------------------------------------------------
        # Render UI
        # ------------------------------------------------------
        fps = 1.0 / (time.time() - t0)
        fps_history.append(fps)
        avg_fps = np.mean(fps_history)

        ui = draw_ui(frame, gesture, conf, avg_fps)
        cv2.imshow("EfficientNet-B2 Gesture Control", ui)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    hand_tracker.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Real-time inference ended.")
    


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print("❌ Checkpoint not found")
        return

    run_realtime_inference(args.checkpoint, args.camera)


if __name__ == "__main__":
    main()
