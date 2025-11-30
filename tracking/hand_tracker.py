# tracking/hand_tracker.py

import mediapipe as mp
import cv2

mp_hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_index_fingertip(frame):
    results = mp_hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not results.multi_hand_landmarks:
        return None
    
    h, w, _ = frame.shape
    hand = results.multi_hand_landmarks[0]
    tip = hand.landmark[8]  # index fingertip
    
    return int(tip.x * w), int(tip.y * h)
