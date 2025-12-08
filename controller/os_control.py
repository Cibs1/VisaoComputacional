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

def get_window_position():
    """Get the current position of the active window (returns (x, y) or None)."""
    if platform.system() == "Windows":
        if win32gui is None:
            return None
        hwnd = win32gui.GetForegroundWindow()
        rect = win32gui.GetWindowRect(hwnd)
        return (rect[0], rect[1])  # top-left corner
    elif platform.system() == "Darwin":  # macOS
        script = '''
        tell application "System Events"
            set frontApp to first application process whose frontmost is true
            tell frontApp
                try
                    set winPos to position of window 1
                    return (item 1 of winPos) & "," & (item 2 of winPos)
                on error
                    return ""
                end try
            end tell
        end tell
        '''
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            try:
                x, y = map(int, result.stdout.strip().split(","))
                return (x, y)
            except:
                return None
        return None
    else:
        return None

def move_window(x, y):
    """Move the active window to the specified screen coordinates (cross-platform)."""
    if platform.system() == "Windows":
        if win32gui is None:
            return
        hwnd = win32gui.GetForegroundWindow()
        # Get current window rect
        rect = win32gui.GetWindowRect(hwnd)
        width = rect[2] - rect[0]
        height = rect[3] - rect[1]
        # Move window (x, y are the new top-left corner)
        win32gui.SetWindowPos(hwnd, win32con.HWND_TOP, int(x), int(y), width, height, 0)
    elif platform.system() == "Darwin":  # macOS
        # Use AppleScript to move window
        script = f'''
        tell application "System Events"
            set frontApp to first application process whose frontmost is true
            tell frontApp
                try
                    set position of window 1 to {{{int(x)}, {int(y)}}}
                on error
                    -- Some windows don't support position setting
                end try
            end tell
        end tell
        '''
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True)
    else:
        pass  # Not implemented for other platforms

def minimize_window():
    """Minimize the active window (cross-platform)."""
    if platform.system() == "Windows":
        if win32gui is None:
            print("⚠️  Window control not available. Install pywin32: pip install pywin32")
            return
        hwnd = win32gui.GetForegroundWindow()
        if hwnd:
            win32gui.ShowWindow(hwnd, win32con.SW_MINIMIZE)
    elif platform.system() == "Darwin":  # macOS
        script = '''
        tell application "System Events"
            set frontApp to first application process whose frontmost is true
            tell frontApp
                try
                    set miniaturized of window 1 to true
                on error
                    keystroke "m" using {command down}
                end try
            end tell
        end tell
        '''
        subprocess.run(["osascript", "-e", script], check=False, capture_output=True)
    else:
        print(f"⚠️  Window minimize not implemented for {platform.system()}")
