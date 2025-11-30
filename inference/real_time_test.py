# inference/real_time_test.py

"""
Real-time hand gesture recognition using webcam.

- Loads a trained MobileNetV2 checkpoint
- Classifies full frames into HaGRID gestures
- Controls the OS:
    * fist  -> palm  : maximize active window
    * palm  -> fist  : restore active window
    * "one"          : activates cursor control (follow index fingertip)
    * "point"        : left click (rate limited)
"""

import os
import sys
import argparse
import time
from collections import deque

import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
import numpy as np
import pyautogui

# ----------------------------------------------------------
# Project root on sys.path (for controller / tracking modules)
# ----------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from controller.os_control import move_cursor, left_click, maximize_window, restore_window, mute_system, unmute_system, move_window, get_window_position
from tracking.hand_tracker_thread import HandTrackerThread


# ---------------------------------------
# MODEL CREATION
# ---------------------------------------
def create_model(num_classes: int):
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(model.last_channel, num_classes)
    )
    return model


# ---------------------------------------
# IMAGE PREPROCESSING (full-frame, no crop)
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

    print("✅ Model loaded!")
    print(f"   Classes:  {len(class_names)}")
    print(f"   Gestures: {', '.join(class_names)}\n")

    return model, class_names


# ---------------------------------------
# SMOOTH PREDICTIONS
# ---------------------------------------
class PredictionSmoother:
    def __init__(self, window_size=5):
        self.window = deque(maxlen=window_size)

    def add(self, pred_idx: int):
        self.window.append(pred_idx)

    def get_smooth_prediction(self):
        if not self.window:
            return None
        # Majority vote in the window
        return max(set(self.window), key=self.window.count)

    def get_confidence(self, prediction_idx: int):
        if not self.window:
            return 0.0
        return self.window.count(prediction_idx) / len(self.window)


# ---------------------------------------
# DRAW UI
# ---------------------------------------
def draw_ui(frame, gesture, confidence, fps, show_stats=True):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Dark top bar
    cv2.rectangle(overlay, (0, 0), (w, 120), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    # Gesture text
    gesture_text = gesture if gesture else "No prediction"
    color = (0, 255, 0) if confidence > 0.6 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)

    cv2.putText(frame, gesture_text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)

    # Confidence bar
    bar_width = int(300 * confidence)
    cv2.rectangle(frame, (20, 70), (320, 90), (50, 50, 50), -1)
    cv2.rectangle(frame, (20, 70), (20 + bar_width, 90), color, -1)
    cv2.putText(frame, f"{confidence * 100:.0f}%", (330, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if show_stats:
        cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit | 's' to toggle stats", (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    return frame


# ---------------------------------------
# MAIN LOOP
# ---------------------------------------
def run_realtime_inference(checkpoint_path, camera_id=0):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️ Using device: {device}\n")

    # Start background hand tracking thread
    hand_tracker = HandTrackerThread()
    hand_tracker.start()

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
    print("   Gestures controlling OS:")
    print("    • fist  → palm  : maximize window")
    print("    • palm  → fist  : restore window")
    print("    • one           : move cursor (index fingertip)")
    print("    • point         : left click")
    print("    • grip          : drag window (move hand to move window)")
    print("    • mute          : mute")
    print("    • two_up + mute : unmute\n")

    fps_counter = deque(maxlen=30)
    show_stats = True

    # ---- STATE FOR OS CONTROL ----
    last_gesture = None
    window_is_maximized = False

    system_is_muted = False
    last_audio_gesture = None  # for the two_up → mute sequence
    mute_confidence_start_time = None  # when mute first reached 100% confidence
    mute_has_triggered = False  # track if mute action has been triggered for current hold
    MUTE_CONFIDENCE_THRESHOLD = 1.0  # 100% confidence required
    MUTE_HOLD_TIME = 1.0  # seconds at 100% before muting

    cursor_mode = False
    cursor_smooth_x = 0.0
    cursor_smooth_y = 0.0
    cursor_alpha = 0.22  # smoothing

    # Window dragging state
    drag_mode = False
    drag_start_x = None
    drag_start_y = None
    window_start_x = None
    window_start_y = None
    drag_alpha = 0.3  # smoothing for window movement

    last_click_time = time.time()
    CLICK_INTERVAL = 0.8  # seconds

    while True:
        frame_start = time.time()

        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        # Mirror image
        frame = cv2.flip(frame, 1)

        # --- CNN inference on full frame ---
        with torch.no_grad():
            input_tensor = transform(frame).unsqueeze(0).to(device)
            out = model(input_tensor)
            probs = torch.softmax(out, dim=1)
            conf_tensor, pred_tensor = probs.max(1)

        raw_pred_idx = pred_tensor.item()
        smoother.add(raw_pred_idx)
        smooth_pred_idx = smoother.get_smooth_prediction()

        if smooth_pred_idx is not None:
            smooth_conf = smoother.get_confidence(smooth_pred_idx)
            gesture = class_names[smooth_pred_idx]
        else:
            smooth_conf = 0.0
            gesture = None

        # -----------------------------
        # WINDOW MAXIMIZE / RESTORE LOGIC
        # -----------------------------
        if gesture is not None and last_gesture is not None and gesture != last_gesture:

            # fist → palm : maximize
            if last_gesture == "fist" and gesture == "palm":
                if not window_is_maximized:
                    print("🖐️ Transition fist → palm → MAXIMIZE window")
                    maximize_window()
                    window_is_maximized = True

            # palm → fist : restore
            if last_gesture == "palm" and gesture == "fist":
                if window_is_maximized:
                    print("✊ Transition palm → fist → RESTORE window")
                    restore_window()
                    window_is_maximized = False

        last_gesture = gesture

                # -----------------------------
        # AUDIO CONTROL (mute / unmute)
        # Mute only triggers after 1 second at 100% confidence
        # -----------------------------
        current_time = time.time()

        # Handle two_up gesture (must be checked before mute)
        if gesture == "two_up" and gesture != last_audio_gesture:
            print("✌️ TWO_UP detected → next MUTE = UNMUTE")
            last_audio_gesture = gesture

        # Handle mute gesture with 1-second hold requirement
        if gesture == "mute" and smooth_conf >= MUTE_CONFIDENCE_THRESHOLD:
            # Mute gesture detected at 100% confidence
            if mute_confidence_start_time is None:
                # First time reaching 100% - start timer
                mute_confidence_start_time = current_time
                mute_has_triggered = False
            else:
                # Check if we've been at 100% for 1 second
                elapsed = current_time - mute_confidence_start_time
                if elapsed >= MUTE_HOLD_TIME and not mute_has_triggered:
                    # Trigger mute/unmute action
                    mute_has_triggered = True
                    
                    if system_is_muted:
                        # Only unmute if two_up came BEFORE this mute
                        if last_audio_gesture == "two_up":
                            unmute_system()
                            system_is_muted = False
                            print("🔊 two_up → mute → UNMUTE")
                        else:
                            print("🔇 Already muted (ignored)")
                    else:
                        mute_system()
                        system_is_muted = True
                        print("🔇 MUTED")
        else:
            # Not mute gesture or confidence dropped below 100% - reset timer
            if mute_confidence_start_time is not None:
                mute_confidence_start_time = None
                mute_has_triggered = False

        # Update gesture memory (only if not mute, since mute is handled above)
        if gesture != "mute":
            last_audio_gesture = gesture


        # -----------------------------
        # CURSOR CONTROL (gesture = "one")
        # -----------------------------
        cursor_mode = (gesture == "one")

        # We still update the tracker with *every* frame
        hand_tracker.update_frame(frame)

        coords = hand_tracker.get_fingertip() if cursor_mode else None

        if cursor_mode and coords is not None:
            x, y = coords
            screen_w, screen_h = pyautogui.size()
            cam_w, cam_h = frame.shape[1], frame.shape[0]

            # Map camera coords → screen coords
            target_x = int((x / cam_w) * screen_w)
            target_y = int((y / cam_h) * screen_h)

            # Smooth cursor to avoid jitter
            cursor_smooth_x = cursor_smooth_x * (1 - cursor_alpha) + target_x * cursor_alpha
            cursor_smooth_y = cursor_smooth_y * (1 - cursor_alpha) + target_y * cursor_alpha

            move_cursor(int(cursor_smooth_x), int(cursor_smooth_y))

        # -----------------------------
        # WINDOW DRAGGING (gesture = "grip")
        # -----------------------------
        grip_mode = (gesture == "grip")
        hand_center = hand_tracker.get_hand_center() if grip_mode else None

        if grip_mode and hand_center is not None:
            h_x, h_y = hand_center
            screen_w, screen_h = pyautogui.size()
            cam_w, cam_h = frame.shape[1], frame.shape[0]

            # Map camera coords → screen coords
            screen_x = (h_x / cam_w) * screen_w
            screen_y = (h_y / cam_h) * screen_h

            if not drag_mode:
                # Start dragging: record initial positions
                drag_mode = True
                drag_start_x = screen_x
                drag_start_y = screen_y
                win_pos = get_window_position()
                if win_pos:
                    window_start_x, window_start_y = win_pos
                    print("✊ GRIP detected → Window dragging started")
                else:
                    drag_mode = False
            else:
                # Continue dragging: calculate delta and move window
                if window_start_x is not None and window_start_y is not None:
                    # Calculate movement delta
                    delta_x = screen_x - drag_start_x
                    delta_y = screen_y - drag_start_y

                    # Apply smoothing
                    if abs(delta_x) > 2 or abs(delta_y) > 2:  # Threshold to avoid micro-movements
                        new_x = window_start_x + delta_x
                        new_y = window_start_y + delta_y

                        # Clamp to screen bounds
                        new_x = max(0, min(new_x, screen_w - 100))
                        new_y = max(0, min(new_y, screen_h - 100))

                        move_window(new_x, new_y)
        else:
            # Stop dragging when grip gesture ends
            if drag_mode:
                drag_mode = False
                drag_start_x = None
                drag_start_y = None
                window_start_x = None
                window_start_y = None
                print("✋ GRIP released → Window dragging stopped")

        # -----------------------------
        # CLICK CONTROL (gesture = "point")
        # Debounced, and can optionally require cursor_mode if you prefer
        # -----------------------------
        now = time.time()
        if gesture == "point" and (now - last_click_time) >= CLICK_INTERVAL:
            left_click()
            last_click_time = now
            print("🖱 Click!")

        # -----------------------------
        # FPS + UI
        # -----------------------------
        fps = 1.0 / (time.time() - frame_start)
        fps_counter.append(fps)
        avg_fps = np.mean(fps_counter) if fps_counter else 0.0

        frame_ui = draw_ui(frame, gesture, smooth_conf, avg_fps, show_stats)
        cv2.imshow("Hand Gesture Recognition (q=quit, s=stats)", frame_ui)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("👋 Quitting...")
            break
        elif key == ord('s'):
            show_stats = not show_stats

    hand_tracker.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Done.")



# ---------------------------------------
# MAIN ENTRY
# ---------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Real-time gesture recognition")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint (e.g. training/checkpoints/best_model.pth)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera ID (default: 0)")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        return

    run_realtime_inference(args.checkpoint, args.camera)


if __name__ == "__main__":
    main()
