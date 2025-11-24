import pyautogui
import pygetwindow as gw
import time

def get_active_window():
    try:
        return gw.getActiveWindow()
    except:
        return None

def is_maximized(win):
    if win is None:
        return False

    screen_w, screen_h = pyautogui.size()

     # Allow generous tolerance for window borders
    tolerance = 50

    width_close   = abs(win.width  - screen_w) < tolerance
    height_close  = abs(win.height - screen_h) < tolerance

    return width_close and height_close

def maximize_window():
    win = get_active_window()
    if win is None:
        return
    
    # Only maximize if not already maximized
    if not is_maximized(win):
        pyautogui.hotkey("alt", "space")
        time.sleep(0.05)
        pyautogui.press("x")

def restore_window():
    
    win = get_active_window()
    if win is None:
        return
    
    print("Window:", win)
    print("is_maximized:", is_maximized(win))
    
    # 👉 Only restore if currently maximized
    if is_maximized(win):
        # Win + Down restores a maximized window
        pyautogui.hotkey("win", "down")
