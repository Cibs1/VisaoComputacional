import cv2
from tracking.hand_tracker import HandTracker
from gestures.detectors import is_open_hand, is_closed_fist, is_pointing
from gestures.state import GestureState
from controller.os_control import maximize_window, restore_window
from controller.cursor_control import CursorController  # NEW

cap = cv2.VideoCapture(0)

tracker = HandTracker()
state = GestureState()
cursor = CursorController()  # NEW

while True:
    ret, frame = cap.read()
    if not ret:
        break

    landmarks = tracker.process(frame)

    if landmarks:
        # -------------------------------
        # GESTURE: Open / Fist (for OS control)
        # -------------------------------
        if is_open_hand(landmarks):
            current_gesture = "OPEN"
        elif is_closed_fist(landmarks):
            current_gesture = "FIST"
        else:
            current_gesture = None

        # Detect transitions
        action = state.update_state(current_gesture)

        # Execute OS control actions
        if action == "MAXIMIZE":
            maximize_window()
            cv2.putText(frame, "MAXIMIZE", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        elif action == "RESTORE":
            restore_window()
            cv2.putText(frame, "RESTORE", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        # -------------------------------
        # GESTURE: Pointing (for cursor)
        # -------------------------------
        #if is_pointing(landmarks):
        #    index_x, index_y = landmarks[8]  # index fingertip

        #    h, w, _ = frame.shape
        #    cursor.move_cursor(index_x, index_y, w, h)

        #    cv2.putText(frame, "POINTING - CURSOR ACTIVE", (20, 100),
        #                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

    # -------------------------------
    # Display Frame
    # -------------------------------
    cv2.imshow("Hand Gesture Control", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
