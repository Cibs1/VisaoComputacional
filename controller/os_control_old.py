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
    return (win.width >= screen_w - 20 and win.height >= screen_h - 20)

def restore_window():
    win = get_active_window()
    if win is None:
        return

    if is_maximized(win):
        pyautogui.hotkey("win", "down")
        time.sleep(0.05)

def maximize_window():
    win = get_active_window()
    if win is None:
        return
    
    if not is_maximized(win):
        pyautogui.hotkey("win", "up")
        time.sleep(0.05)
