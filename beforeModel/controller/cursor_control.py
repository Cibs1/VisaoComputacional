import pyautogui

class CursorController:
    def __init__(self, smooth_factor=0.2):
        self.smooth_factor = smooth_factor
        self.prev_x = None
        self.prev_y = None

        # Get screen dimensions
        self.screen_w, self.screen_h = pyautogui.size()

    def move_cursor(self, finger_x, finger_y, cam_w, cam_h):
        # Convert camera space → screen space
        screen_x = (finger_x / cam_w) * self.screen_w
        screen_y = (finger_y / cam_h) * self.screen_h

        # If first frame, no smoothing yet
        if self.prev_x is None:
            self.prev_x = screen_x
            self.prev_y = screen_y

        # Smooth movement (EMA)
        smooth_x = self.prev_x + (screen_x - self.prev_x) * self.smooth_factor
        smooth_y = self.prev_y + (screen_y - self.prev_y) * self.smooth_factor

        self.prev_x = smooth_x
        self.prev_y = smooth_y

        # Move OS cursor
        pyautogui.moveTo(smooth_x, smooth_y)
