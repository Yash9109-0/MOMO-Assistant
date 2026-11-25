"""Normalized key name mappings and validation across Windows, macOS, and Linux."""

from __future__ import annotations

from collections.abc import Sequence

import pyautogui

from screenpilot.control.platform_utils import OSName, get_os_name


class InvalidKeyError(ValueError):
    """Raised when an unknown or unsupported key name is requested."""


_COMMON_ALIASES: dict[str, str] = {
    "control": "ctrl",
    "lctrl": "ctrlleft",
    "rctrl": "ctrlright",
    "option": "alt",
    "lalt": "altleft",
    "ralt": "altright",
    "lshift": "shiftleft",
    "rshift": "shiftright",
    "return": "enter",
    "esc": "escape",
    "del": "delete",
    "ins": "insert",
    "spacebar": "space",
    "pgup": "pageup",
    "pgdn": "pagedown",
    "prtsc": "printscreen",
    "caps": "capslock",
    "bs": "backspace",
}

_SUPER_ALIASES: set[str] = {"cmd", "command", "win", "windows", "super", "meta"}

ALLOWED_KEYS: frozenset[str] = frozenset(pyautogui.KEYBOARD_KEYS)

COMMON_SHORTCUTS: dict[OSName, dict[str, list[str]]] = {
    "windows": {
        "copy": ["ctrl", "c"],
        "paste": ["ctrl", "v"],
        "cut": ["ctrl", "x"],
        "select_all": ["ctrl", "a"],
        "undo": ["ctrl", "z"],
        "save": ["ctrl", "s"],
        "find": ["ctrl", "f"],
        "new_tab": ["ctrl", "t"],
        "close_tab": ["ctrl", "w"],
        "close_window": ["alt", "f4"],
        "switch_app": ["alt", "tab"],
    },
    "macos": {
        "copy": ["cmd", "c"],
        "paste": ["cmd", "v"],
        "cut": ["cmd", "x"],
        "select_all": ["cmd", "a"],
        "undo": ["cmd", "z"],
        "save": ["cmd", "s"],
        "find": ["cmd", "f"],
        "new_tab": ["cmd", "t"],
        "close_tab": ["cmd", "w"],
        "close_window": ["cmd", "q"],
        "switch_app": ["cmd", "tab"],
    },
    "linux": {
        "copy": ["ctrl", "c"],
        "paste": ["ctrl", "v"],
        "cut": ["ctrl", "x"],
        "select_all": ["ctrl", "a"],
        "undo": ["ctrl", "z"],
        "save": ["ctrl", "s"],
        "find": ["ctrl", "f"],
        "new_tab": ["ctrl", "t"],
        "close_tab": ["ctrl", "w"],
        "close_window": ["alt", "f4"],
        "switch_app": ["alt", "tab"],
    },
}


def get_shortcuts_for_os(os_name: OSName | None = None) -> dict[str, list[str]]:
    """Return the common keyboard shortcut table for the active or specified OS."""
    target_os = os_name or get_os_name()
    return COMMON_SHORTCUTS[target_os]


def normalize_key(key: str, os_name: OSName | None = None) -> str:
    """Normalize a key name or alias into a valid `pyautogui` key name.

    - `"cmd"` / `"command"` / `"win"` / `"windows"` / `"super"` / `"meta"` map to
      `"command"` on macOS and `"win"` on Windows/Linux.
    - `"ctrl"` stays `"ctrl"` on all platforms (including macOS).
    - Raises `InvalidKeyError` if the resulting key is not supported by `pyautogui`.
    """
    if not key or not key.strip():
        raise InvalidKeyError("Key name cannot be empty.")

    target_os = os_name or get_os_name()
    cleaned = key.strip().lower()

    if cleaned in _SUPER_ALIASES:
        normalized = "command" if target_os == "macos" else "win"
    else:
        normalized = _COMMON_ALIASES.get(cleaned, cleaned)

    if normalized not in ALLOWED_KEYS:
        raise InvalidKeyError(f"Unsupported key name: {key!r} (normalized: {normalized!r})")
    return normalized


def normalize_keys(keys: Sequence[str], os_name: OSName | None = None) -> list[str]:
    """Normalize and validate a sequence of key names."""
    if not keys:
        raise InvalidKeyError("Key sequence cannot be empty.")
    return [normalize_key(k, os_name=os_name) for k in keys]
