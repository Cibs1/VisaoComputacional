# tracking/hand_tracker_thread.py

import threading
import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

class HandTrackerThread:
    """
    Background Mediapipe hand tracker.

    - Call update_frame(frame) from main thread to send latest frame.
    - get_fingertip() returns last index fingertip coords (x, y) in image space.
    - get_bbox() returns last hand bounding box (x_min, y_min, x_max, y_max).
    """

    def __init__(self, max_queue=1):
        self.queue = deque(maxlen=max_queue)
        self.lock = threading.Lock()
        self.running = False

        self.last_fingertip = None
        self.last_bbox = None

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5
        )

        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.running = True
        self.thread.start()

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.hands.close()

    def update_frame(self, frame):
        """
        Push latest BGR frame (numpy array) from main thread.
        """
        with self.lock:
            self.queue.append(frame.copy())

    def get_fingertip(self):
        """
        Returns (x, y) of index fingertip in image coords or None.
        """
        return self.last_fingertip

    def get_bbox(self):
        """
        Returns (x_min, y_min, x_max, y_max) of last hand or None.
        """
        return self.last_bbox

    # ---------------- internal loop ----------------
    def _run(self):
        while self.running:
            frame = None
            with self.lock:
                if self.queue:
                    frame = self.queue[-1]

            if frame is None:
                time.sleep(0.005)
                continue

            h, w, _ = frame.shape
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)

            if results.multi_hand_landmarks:
                handLms = results.multi_hand_landmarks[0]

                xs = [lm.x * w for lm in handLms.landmark]
                ys = [lm.y * h for lm in handLms.landmark]

                x_min, x_max = int(min(xs)), int(max(xs))
                y_min, y_max = int(min(ys)), int(max(ys))

                # small padding
                pad = 20
                x_min = max(0, x_min - pad)
                y_min = max(0, y_min - pad)
                x_max = min(w - 1, x_max + pad)
                y_max = min(h - 1, y_max + pad)

                self.last_bbox = (x_min, y_min, x_max, y_max)

                # index fingertip = landmark 8
                tip = handLms.landmark[8]
                self.last_fingertip = (int(tip.x * w), int(tip.y * h))
            else:
                self.last_bbox = None
                self.last_fingertip = None

            time.sleep(0.005)
