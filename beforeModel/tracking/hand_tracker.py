import mediapipe as mp
import cv2
from config import DETECTION_CONFIDENCE, TRACKING_CONFIDENCE, MAX_HANDS

class HandTracker:
    def __init__(self):
        mp_hands = mp.solutions.hands

        self.hands = mp_hands.Hands(
            max_num_hands=MAX_HANDS,
            min_detection_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE
        )

        self.drawer = mp.solutions.drawing_utils

    def process(self, frame):
        imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(imgRGB)

        if not results.multi_hand_landmarks:
            return None

        hand = results.multi_hand_landmarks[0]
        self.drawer.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)

        h, w, _ = frame.shape
        landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in hand.landmark]

        return landmarks
