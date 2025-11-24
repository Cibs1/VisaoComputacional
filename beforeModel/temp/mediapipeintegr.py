import cv2
import mediapipe as mp
import math
from gestures import is_open_hand, is_closed_fist

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,                # You can set 2 if you want 2-hand control
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    # Convert to RGB (MediaPipe requirement)
    imgRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    # If a hand is detected
    if results.multi_hand_landmarks:
        handLms = results.multi_hand_landmarks[0]  # take the first hand

        # Draw landmarks
        mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

        # === STEP 3: Extract coordinates ===
        h, w, _ = frame.shape
        landmarks = []

        for lm in handLms.landmark:
            cx, cy = int(lm.x * w), int(lm.y * h)
            landmarks.append((cx, cy))

        # === STEP 4: Normalize landmarks ===
        # 1. Convert to relative coordinates (subtract wrist)
        wrist_x, wrist_y = landmarks[0]
        rel_landmarks = [(x - wrist_x, y - wrist_y) for (x, y) in landmarks]

        # 2. Scale them (divide by max distance)
        max_value = max([abs(x) for x, y in rel_landmarks] +
                [abs(y) for x, y in rel_landmarks])  # biggest coordinate

        norm_landmarks = [(x / max_value, y / max_value) for (x, y) in rel_landmarks]

        # 3. Flatten into a feature vector (42 values)
        feature_vector = []
        for x, y in norm_landmarks:
            feature_vector.append(x)
            feature_vector.append(y)

        print(feature_vector)  # debug print

        # Gesture detection
        if is_open_hand(landmarks):
            cv2.putText(frame, "OPEN HAND", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        
        if is_closed_fist(landmarks):
            cv2.putText(frame, "CLOSED FIST", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)


    cv2.imshow("Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()

#STEP4: Normalizing the landmarks for position invariance
#converrting the raw coordinates into a feature vector:

#→ centered around the wrist
#→ scaled so hand size becomes ~1
#→ flattened to a 42-dimensional vector