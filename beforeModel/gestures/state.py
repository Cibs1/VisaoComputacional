class GestureState:
    def __init__(self):
        self.last_gesture = None

    def update_state(self, current_gesture):
        """
        Detects transitions:
        CLOSED_FIST -> OPEN_HAND  = maximize
        OPEN_HAND   -> CLOSED_FIST = restore
        """

        action = None

        if self.last_gesture is None:
            # first frame, just store
            self.last_gesture = current_gesture
            return None

        # Transition: fist -> open
        if self.last_gesture == "FIST" and current_gesture == "OPEN":
            action = "MAXIMIZE"

        # Transition: open -> fist
        elif self.last_gesture == "OPEN" and current_gesture == "FIST":
            action = "RESTORE"

        # update state
        self.last_gesture = current_gesture
        return action
