# tracking/hand_tracker_thread.py

import cv2
import mediapipe as mp
import threading
import time

class HandTrackerThread:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5
        )

        self.lock = threading.Lock()
        self.latest_frame = None

        self.latest_fingertip = None
        self.latest_hand_center = None
        self.latest_bbox = None

        self.running = False

    # -------------------------------
    # Thread control
    # -------------------------------
    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        self.running = False
        self.hands.close()

    # -------------------------------
    # Frame input + getters
    # -------------------------------
    def update_frame(self, frame):
        with self.lock:
            self.latest_frame = frame.copy()

    def get_fingertip(self):
        with self.lock:
            return self.latest_fingertip

    def get_hand_center(self):
        with self.lock:
            return self.latest_hand_center

    def get_bbox(self):
        with self.lock:
            return self.latest_bbox

    # -------------------------------
    # Background processing loop
    # -------------------------------
    def _loop(self):
        while self.running:
            # Get latest frame
            with self.lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()

            if frame is None:
                time.sleep(0.005)
                continue

            h, w, _ = frame.shape
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)

            fingertip = None
            hand_center = None
            bbox = None

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]

                # Extract fingertip
                lm_tip = hand.landmark[8]
                fingertip = (int(lm_tip.x * w), int(lm_tip.y * h))

                # Wrist landmark for center
                lm_wrist = hand.landmark[0]
                hand_center = (int(lm_wrist.x * w), int(lm_wrist.y * h))

                # Bounding box
                xs = [lm.x * w for lm in hand.landmark]
                ys = [lm.y * h for lm in hand.landmark]

                x_min, x_max = int(min(xs)), int(max(xs))
                y_min, y_max = int(min(ys)), int(max(ys))

                padding = 20
                x_min = max(0, x_min - padding)
                y_min = max(0, y_min - padding)
                x_max = min(w - 1, x_max + padding)
                y_max = min(h - 1, y_max + padding)

                bbox = (x_min, y_min, x_max, y_max)
            else:
                fingertip = None
                hand_center = None
                bbox = None

            # Store results
            with self.lock:
                self.latest_fingertip = fingertip
                self.latest_hand_center = hand_center
                self.latest_bbox = bbox

            time.sleep(0.005)
