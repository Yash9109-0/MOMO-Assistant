"""Unit tests for control.keys, control.platform_utils, and control.executor."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from PIL import Image

from screenpilot.control import platform_utils
from screenpilot.control.executor import Executor
from screenpilot.control.keys import InvalidKeyError, normalize_key, normalize_keys
from screenpilot.core.schema import (
    ClickAction,
    KeyAction,
    OpenAppAction,
    OpenUrlAction,
    ScreenshotZoomAction,
    ScrollAction,
    TypeAction,
)
from screenpilot.screen.capture import CapturedFrame


def _make_frame() -> CapturedFrame:
    return CapturedFrame(
        image=Image.new("RGB", (1280, 720)),
        original_size=(1920, 1080),
        scaled_size=(1280, 720),
        monitor_offset=(100, 50),
        scale_factor=1.0,
        timestamp=0.0,
    )


def test_key_alias_normalization() -> None:
    """Key aliases normalize correctly per OS and reject unknown keys."""
    assert normalize_key("cmd", os_name="macos") == "command"
    assert normalize_key("super", os_name="macos") == "command"
    assert normalize_key("ctrl", os_name="macos") == "ctrl"
    assert normalize_key("cmd", os_name="windows") == "win"
    assert normalize_key("meta", os_name="linux") == "win"
    assert normalize_keys(["Control", "Return", "Esc"], os_name="windows") == [
        "ctrl",
        "enter",
        "escape",
    ]

    with pytest.raises(InvalidKeyError):
        normalize_key("nonexistent_key_xyz")


def test_executor_click_and_scroll_coords(monkeypatch: pytest.MonkeyPatch) -> None:
    """Executor converts normalized coords via screen/coords.py and calls pyautogui."""
    mock_pg = MagicMock()
    monkeypatch.setattr("screenpilot.control.executor.pyautogui", mock_pg)

    executor = Executor(move_duration=0.2, pause_s=0.05)
    assert mock_pg.FAILSAFE is True
    assert mock_pg.PAUSE == 0.05

    frame = _make_frame()
    res = executor.execute(ClickAction(type="click", x=500, y=500, button="right", clicks=2), frame)
    assert res.ok is True
    # (500, 500) on 1920x1080 + offset (100, 50) -> (1060, 590)
    mock_pg.moveTo.assert_called_with(1060, 590, duration=0.2)
    mock_pg.click.assert_called_with(x=1060, y=590, clicks=2, button="right")

    res_scroll = executor.execute(
        ScrollAction(type="scroll", x=0, y=0, direction="down", amount=4), frame
    )
    assert res_scroll.ok is True
    mock_pg.scroll.assert_called_with(-4, x=100, y=50)


def test_executor_type_ascii_vs_paste(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short ASCII uses write(); non-ASCII or >30 chars uses clipboard paste and restores."""
    mock_pg = MagicMock()
    mock_clip = MagicMock()
    mock_clip.paste.return_value = "previous-clip"
    monkeypatch.setattr("screenpilot.control.executor.pyautogui", mock_pg)
    monkeypatch.setattr("screenpilot.control.executor.pyperclip", mock_clip)
    monkeypatch.setattr("screenpilot.control.executor.get_paste_modifier", lambda: "ctrl")

    executor = Executor()

    res_short = executor.execute(TypeAction(type="type", text="hello"))
    assert res_short.ok is True
    mock_pg.write.assert_called_once_with("hello", interval=0.02)

    res_unicode = executor.execute(TypeAction(type="type", text="café 🚀"))
    assert res_unicode.ok is True
    assert mock_clip.copy.call_args_list[0].args == ("café 🚀",)
    assert mock_clip.copy.call_args_list[-1].args == ("previous-clip",)
    mock_pg.hotkey.assert_called_with("ctrl", "v")


def test_executor_key_open_and_safety_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """Key combos, open_url, open_app, zoom, and safety blocking behave as expected."""
    mock_pg = MagicMock()
    mock_popen = MagicMock()
    mock_web = MagicMock(return_value=True)
    monkeypatch.setattr("screenpilot.control.executor.pyautogui", mock_pg)
    monkeypatch.setattr("screenpilot.control.executor.subprocess.Popen", mock_popen)
    monkeypatch.setattr("screenpilot.control.executor.webbrowser.open", mock_web)

    executor = Executor()
    assert executor.execute(KeyAction(type="key", keys=["ctrl", "c"])).ok is True
    mock_pg.hotkey.assert_called_with("ctrl", "c")

    assert executor.execute(OpenUrlAction(type="open_url", url="https://example.com")).ok is True
    mock_web.assert_called_once_with("https://example.com", new=2)

    assert executor.execute(OpenAppAction(type="open_app", name="notepad")).ok is True
    assert mock_popen.called

    zoom_res = executor.execute(ScreenshotZoomAction(type="screenshot_zoom", cell="B3"))
    assert zoom_res.ok is True

    blocked_exec = Executor(safety_checker=lambda _action: "blocked")
    blocked_res = blocked_exec.execute(KeyAction(type="key", keys=["enter"]))
    assert blocked_res.ok is False
    assert "blocked" in (blocked_res.error or "").lower()


def test_wayland_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wayland detection logs a warning on Linux."""
    monkeypatch.setattr(platform_utils, "get_os_name", lambda: "linux")
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setattr(platform_utils, "_wayland_warned", False)

    assert platform_utils.warn_if_wayland() is True
