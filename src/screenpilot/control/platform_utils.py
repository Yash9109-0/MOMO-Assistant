"""Platform detection and OS-specific helpers for Windows, macOS, and Linux."""

from __future__ import annotations

import os
import sys
from typing import Literal

import pyautogui
from loguru import logger

OSName = Literal["windows", "macos", "linux"]
LinuxSessionType = Literal["x11", "wayland", "unknown"]

_wayland_warned = False


def get_os_name() -> OSName:
    """Return normalized OS identifier: `'windows'`, `'macos'`, or `'linux'`."""
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def get_linux_session_type() -> LinuxSessionType | None:
    """Detect Linux display server session type, or `None` on non-Linux OSes."""
    if get_os_name() != "linux":
        return None

    session_type = os.environ.get("XDG_SESSION_TYPE", "").strip().lower()
    if session_type == "wayland":
        return "wayland"
    if session_type == "x11":
        return "x11"
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return "unknown"


def warn_if_wayland() -> bool:
    """Log a clear warning if running under a Linux Wayland session.

    Returns:
        `True` if Wayland was detected, `False` otherwise.
    """
    global _wayland_warned
    if get_linux_session_type() != "wayland":
        return False

    if not _wayland_warned:
        logger.warning(
            "Wayland session detected. `pyautogui` input injection and `mss` screen capture "
            "may not work under Wayland. Please switch to an X11 session or run under XWayland."
        )
        _wayland_warned = True
    return True


def get_paste_modifier(os_name: OSName | None = None) -> str:
    """Return the platform paste modifier key (`'command'` on macOS, `'ctrl'` elsewhere)."""
    target_os = os_name or get_os_name()
    return "command" if target_os == "macos" else "ctrl"


def get_dpi_scale() -> float:
    """Return the primary display DPI scale factor (1.0 if unavailable)."""
    if get_os_name() == "windows":
        try:
            import ctypes

            user32 = ctypes.windll.user32
            dpi = user32.GetDpiForSystem()
            if dpi > 0:
                return dpi / 96.0
        except Exception:
            return 1.0
    return 1.0


def get_screen_size() -> tuple[int, int]:
    """Return `(width, height)` of the primary screen via `pyautogui`."""
    size = pyautogui.size()
    return int(size[0]), int(size[1])


def get_active_window_title() -> str:
    """Return the active window title for the current OS, or `""` if unavailable."""
    os_name = get_os_name()
    try:
        if os_name == "windows":
            import pygetwindow as gw  # type: ignore[import-untyped]

            win = gw.getActiveWindow()
            return str(win.title).strip() if win and win.title else ""

        if os_name == "macos":
            import subprocess

            script = (
                'tell application "System Events" to get name of '
                "(first application process whose frontmost is true)"
            )
            out = subprocess.check_output(["osascript", "-e", script], text=True, timeout=1.0)
            return out.strip()

        if os_name == "linux":
            import shutil
            import subprocess

            if shutil.which("xdotool"):
                out = subprocess.check_output(
                    ["xdotool", "getactivewindow", "getwindowname"],
                    text=True,
                    timeout=1.0,
                )
                return out.strip()
            if shutil.which("wmctrl"):
                out = subprocess.check_output(
                    ["wmctrl", "-a", ":ACTIVE:", "-v"], text=True, timeout=1.0
                )
                return out.strip()
    except Exception:
        return ""
    return ""


def check_platform_permissions() -> list[str]:
    """Check OS-specific permissions and return human-readable warnings/guidance."""
    warnings: list[str] = []
    os_name = get_os_name()

    if os_name == "macos":
        try:
            import ctypes

            cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            if (
                hasattr(cg, "CGPreflightScreenCaptureAccess")
                and not cg.CGPreflightScreenCaptureAccess()
            ):
                warnings.append(
                    "macOS Screen Recording permission missing: enable in "
                    "System Settings -> Privacy & Security -> Screen Recording."
                )
        except Exception:
            warnings.append(
                "Verify macOS Screen Recording permission in "
                "System Settings -> Privacy & Security -> Screen Recording."
            )

        try:
            import ctypes

            app_services = ctypes.CDLL(
                "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
            )
            if (
                hasattr(app_services, "AXIsProcessTrusted")
                and not app_services.AXIsProcessTrusted()
            ):
                warnings.append(
                    "macOS Accessibility permission missing: enable in "
                    "System Settings -> Privacy & Security -> Accessibility."
                )
        except Exception:
            pass

        warnings.append(
            "Ensure Microphone access is enabled in "
            "System Settings -> Privacy & Security -> Microphone if using voice."
        )

    elif os_name == "linux":
        if get_linux_session_type() == "wayland":
            warnings.append(
                "Wayland session detected: `pyautogui` and `mss` may not work. "
                "Switch to an X11 session or run under XWayland."
            )

    elif os_name == "windows":
        try:
            import ctypes

            is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
            if not is_admin:
                warnings.append(
                    "Running without Administrator privileges: ScreenPilot cannot interact "
                    "with elevated (admin) windows unless launched as Administrator."
                )
        except Exception:
            pass

    return warnings


APP_ALIASES: dict[str, dict[OSName, list[str]]] = {
    "chrome": {
        "windows": ["chrome", "chrome.exe"],
        "macos": ["Google Chrome"],
        "linux": ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser"],
    },
    "firefox": {
        "windows": ["firefox", "firefox.exe"],
        "macos": ["Firefox"],
        "linux": ["firefox"],
    },
    "edge": {
        "windows": ["msedge", "msedge.exe"],
        "macos": ["Microsoft Edge"],
        "linux": ["microsoft-edge"],
    },
    "vscode": {
        "windows": ["code", "Code.exe"],
        "macos": ["Visual Studio Code"],
        "linux": ["code"],
    },
    "code": {
        "windows": ["code", "Code.exe"],
        "macos": ["Visual Studio Code"],
        "linux": ["code"],
    },
    "terminal": {
        "windows": ["wt", "cmd"],
        "macos": ["Terminal"],
        "linux": ["gnome-terminal", "konsole", "xfce4-terminal", "x-terminal-emulator", "xterm"],
    },
    "files": {
        "windows": ["explorer"],
        "macos": ["Finder"],
        "linux": ["nautilus", "dolphin", "thunar", "xdg-open"],
    },
    "notepad": {
        "windows": ["notepad"],
        "macos": ["TextEdit"],
        "linux": ["gedit", "kate", "mousepad", "xed"],
    },
}


def get_free_ram_gb() -> float:
    """Return available system RAM in gigabytes using `psutil`."""
    import psutil

    return psutil.virtual_memory().available / (1024.0**3)


def check_low_ram_warning(threshold_gb: float = 1.5) -> str | None:
    """Return a warning message if free RAM is below `threshold_gb`, else `None`."""
    try:
        free_gb = get_free_ram_gb()
    except Exception:
        return None
    if free_gb < threshold_gb:
        return (
            f"Low free RAM detected ({free_gb:.2f} GB available < {threshold_gb:.1f} GB). "
            "Please close other applications for smooth local AI and voice performance."
        )
    return None


def resolve_app_candidates(name: str, os_name: OSName | None = None) -> list[str]:
    """Resolve a friendly app name (e.g. `'chrome'`) to OS-specific launch candidates."""
    cleaned = name.strip()
    target_os = os_name or get_os_name()
    aliases = APP_ALIASES.get(cleaned.lower(), {}).get(target_os)
    if aliases:
        return list(aliases)
    return [cleaned]
