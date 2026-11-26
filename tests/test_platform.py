"""Unit tests for cross-platform shortcuts, app aliases, prompt OS injection, and offline STT."""

from __future__ import annotations

import pytest

from screenpilot.config import VoiceSettings
from screenpilot.control.keys import get_shortcuts_for_os
from screenpilot.control.platform_utils import check_low_ram_warning, resolve_app_candidates
from screenpilot.llm.prompts import build_system_prompt
from screenpilot.voice.stt import SpeechToText


def test_shortcuts_and_prompt_injection_per_os() -> None:
    """System prompt injects active OS and OS-specific shortcuts."""
    mac_shortcuts = get_shortcuts_for_os("macos")
    win_shortcuts = get_shortcuts_for_os("windows")

    assert mac_shortcuts["copy"] == ["cmd", "c"]
    assert mac_shortcuts["close_window"] == ["cmd", "q"]
    assert win_shortcuts["copy"] == ["ctrl", "c"]
    assert win_shortcuts["close_window"] == ["alt", "f4"]

    mac_prompt = build_system_prompt("macos")
    assert "ACTIVE PLATFORM: macos" in mac_prompt
    assert "cmd + c" in mac_prompt

    linux_prompt = build_system_prompt("linux")
    assert "ACTIVE PLATFORM: linux" in linux_prompt
    assert "ctrl + c" in linux_prompt


def test_app_name_aliasing_per_os() -> None:
    """Friendly app names resolve to OS-specific executables/bundle names."""
    assert "Google Chrome" in resolve_app_candidates("chrome", os_name="macos")
    assert "chrome.exe" in resolve_app_candidates("chrome", os_name="windows")
    assert "google-chrome" in resolve_app_candidates("chrome", os_name="linux")
    assert resolve_app_candidates("custom_app", os_name="linux") == ["custom_app"]


def test_stt_offline_error_message() -> None:
    """SpeechToText provides a clear offline message if first-run model download fails."""

    def failing_factory(*_args: object, **_kwargs: object) -> object:
        raise OSError("Network unreachable")

    stt = SpeechToText(VoiceSettings(whisper_model="base.en"), model_factory=failing_factory)
    import numpy as np

    with pytest.raises(RuntimeError, match="offline on first run"):
        stt.transcribe(np.ones(1600, dtype=np.float32))


def test_low_ram_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """check_low_ram_warning triggers below 1.5 GB free RAM and stays silent above."""
    monkeypatch.setattr("screenpilot.control.platform_utils.get_free_ram_gb", lambda: 1.1)
    warn = check_low_ram_warning(1.5)
    assert warn is not None and "1.10 GB" in warn

    monkeypatch.setattr("screenpilot.control.platform_utils.get_free_ram_gb", lambda: 3.5)
    assert check_low_ram_warning(1.5) is None
