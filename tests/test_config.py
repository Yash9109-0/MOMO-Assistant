"""Tests for ScreenPilot configuration loading and defaults."""

from __future__ import annotations

from pathlib import Path

import pytest

from screenpilot.config import DEFAULT_FREE_VISION_MODELS, Settings, load_settings


def test_default_settings_when_file_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading from a nonexistent YAML file returns valid default Settings."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("screenpilot.config.load_api_key_from_keyring", lambda: "")
    settings = load_settings(settings_path=tmp_path / "nonexistent.yaml", env_path=None)

    assert isinstance(settings, Settings)
    assert settings.openrouter.api_key == ""
    assert settings.openrouter.base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter.models == DEFAULT_FREE_VISION_MODELS
    assert settings.openrouter.requests_per_minute == 15
    assert settings.hardware_profile == "low_vram"
    assert settings.ollama.preferred_models == ["qwen2.5vl:3b", "gemma3:4b"]
    assert settings.ollama.num_ctx == 3072
    assert settings.ollama.num_predict == 400
    assert settings.ollama.temperature == 0.1
    assert settings.ollama.keep_alive == "10m"
    assert settings.ollama.screenshot_max_width == 960
    assert settings.agent.max_steps == 25
    assert settings.agent.step_delay_s == 0.15
    assert settings.agent.screenshot_max_width == 1024
    assert settings.agent.use_grid_overlay is True
    assert settings.agent.confirm_dangerous is True
    assert settings.agent.confirm_before_task is False
    assert settings.agent.save_run_logs is True
    assert settings.input.mode == "both"
    assert settings.voice.whisper_model == "base.en"
    assert settings.voice.language == "en"
    assert settings.voice.device == "cpu"
    assert settings.voice.compute_type == "int8"
    assert settings.voice.continuous_listening is True
    assert settings.voice.tts_enabled is True
    assert settings.hotkeys.emergency_stop == "<ctrl>+<alt>+<shift>+x"


def test_load_repo_settings_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading the repository settings.yaml succeeds and matches expected defaults."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = load_settings(settings_path="settings.yaml", env_path=None)

    assert settings.agent.max_steps == 25
    assert settings.input.mode in ("voice", "text", "both")
    assert len(settings.openrouter.models) >= 1
    assert all(
        model.endswith(":free") or model == "openrouter/free"
        for model in settings.openrouter.models
    )


def test_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables override YAML and default values."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-123")
    monkeypatch.setenv("SCREENPILOT_INPUT_MODE", "text")
    monkeypatch.setenv("SCREENPILOT_AGENT_MAX_STEPS", "10")

    settings = load_settings(settings_path=tmp_path / "missing.yaml", env_path=None)

    assert settings.openrouter.api_key == "sk-or-test-123"
    assert settings.input.mode == "text"
    assert settings.agent.max_steps == 10
