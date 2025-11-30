# tracking/hand_tracker_thread.py

import cv2
import mediapipe as mp
import threading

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
        self.latest_coords = None
        self.latest_hand_center = None
        self.running = False

    def start(self):
        """Start background thread."""
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self):
        """Stop background thread."""
        self.running = False

    def update_frame(self, frame):
        """Receive frame from main thread."""
        with self.lock:
            self.latest_frame = frame.copy()

    def get_fingertip(self):
        """Get latest processed fingertip coordinates."""
        with self.lock:
            return self.latest_coords
    
    def get_hand_center(self):
        """Get hand center (wrist) coordinates for dragging."""
        with self.lock:
            return self.latest_hand_center

    def _loop(self):
        """Tracking loop (runs in background thread)."""
        while self.running:
            with self.lock:
                frame = None if self.latest_frame is None else self.latest_frame.copy()

            if frame is None:
                continue

            # Process with Mediapipe
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(img_rgb)

            fingertip = None
            hand_center = None

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]

                h, w, _ = frame.shape
                
                # Get INDEX fingertip (landmark id 8)
                lm = hand.landmark[8]
                fingertip = (int(lm.x * w), int(lm.y * h))
                
                # Get wrist (landmark id 0) for hand center
                wrist = hand.landmark[0]
                hand_center = (int(wrist.x * w), int(wrist.y * h))

            with self.lock:
                self.latest_coords = fingertip
                self.latest_hand_center = hand_center
