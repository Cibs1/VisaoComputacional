import time
from config import THRESHOLD_SWIPE_SPEED, MIN_TRAVEL_DISTANCE

class MovementTracker:
    def __init__(self):
        self.last_position = None
        self.last_time = None
        self.swipe_streak = 0

    def update(self, wrist_pos):
        x, y = wrist_pos
        t = time.time()

        if self.last_position is None:
            self.last_position = (x, y)
            self.last_time = t
            return None

        dx = x - self.last_position[0]
        dy = y - self.last_position[1]
        dt = t - self.last_time

        if dt == 0:
            return None

        # Dead zone for mini-shakes
        if abs(dx) < MIN_TRAVEL_DISTANCE and abs(dy) < MIN_TRAVEL_DISTANCE:
            self.last_position = (x, y)
            self.last_time = t
            self.swipe_streak = 0
            return None

        speed_x = dx / dt

        # Debug (optional):
        # print(f"dx={dx:.1f}, speed_x={speed_x:.1f}, streak={self.swipe_streak}")

        self.last_position = (x, y)
        self.last_time = t

        # Swipe streak logic
        if abs(speed_x) > THRESHOLD_SWIPE_SPEED:
            self.swipe_streak += 1
        else:
            self.swipe_streak = 0

        if self.swipe_streak >= 2:  # 2-frame confirmation
            self.swipe_streak = 0
            return "SWIPE_RIGHT" if speed_x > 0 else "SWIPE_LEFT"

        return None
