import win32gui
import win32con
import pyautogui
import time

def maximize_window():
    hwnd = win32gui.GetForegroundWindow()
    win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)

def restore_window():
    hwnd = win32gui.GetForegroundWindow()
    win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)

def move_cursor(x, y):
    pyautogui.moveTo(x, y, duration=0)  # no smoothing here

def left_click():
    pyautogui.click()

def double_click():
    pyautogui.doubleClick()

def mute_system():
    """Mute system volume."""
    pyautogui.press("volumemute")
    print("🔇 System MUTED")

def unmute_system():
    """Unmute system volume."""
    # On Windows, pressing volumemute toggles mute/unmute.
    # To FORCE unmute, press volume up then immediately volume down.
    pyautogui.press("volumeup")
    time.sleep(0.05)
    pyautogui.press("volumedown")
    print("🔊 System UNMUTED")