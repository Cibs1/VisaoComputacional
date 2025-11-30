import platform
import pyautogui
import time
import subprocess

# Platform-specific imports
win32gui = None
win32con = None
if platform.system() == "Windows":
    try:
        import win32gui
        import win32con
    except ImportError:
        print("⚠️  pywin32 not installed. Install with: pip install pywin32")

def maximize_window():
    """Maximize the active window (cross-platform)."""
    if platform.system() == "Windows":
        if win32gui is None:
            print("⚠️  Window control not available. Install pywin32: pip install pywin32")
            return
        hwnd = win32gui.GetForegroundWindow()
        win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
    elif platform.system() == "Darwin":  # macOS
        # Use AppleScript to toggle fullscreen (macOS equivalent of maximize)
        script = '''
        tell application "System Events"
            set frontApp to first application process whose frontmost is true
            tell frontApp
                try
                    set value of attribute "AXFullScreen" of window 1 to true
                on error
                    -- Fallback: use keyboard shortcut for fullscreen
                    keystroke "f" using {command down, control down}
                end try
            end tell
        end tell
        '''
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True)
    else:
        print(f"⚠️  Window maximize not implemented for {platform.system()}")

def restore_window():
    """Restore the active window (cross-platform)."""
    if platform.system() == "Windows":
        if win32gui is None:
            print("⚠️  Window control not available. Install pywin32: pip install pywin32")
            return
        hwnd = win32gui.GetForegroundWindow()
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    elif platform.system() == "Darwin":  # macOS
        # Use AppleScript to exit fullscreen/restore window
        script = '''
        tell application "System Events"
            set frontApp to first application process whose frontmost is true
            tell frontApp
                try
                    set value of attribute "AXFullScreen" of window 1 to false
                on error
                    -- Fallback: use keyboard shortcut to exit fullscreen
                    keystroke "f" using {command down, control down}
                end try
            end tell
        end tell
        '''
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True)
    else:
        print(f"⚠️  Window restore not implemented for {platform.system()}")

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