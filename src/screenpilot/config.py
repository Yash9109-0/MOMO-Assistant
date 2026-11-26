"""Configuration management for ScreenPilot using Pydantic, YAML, and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_FREE_VISION_MODELS: list[str] = [
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "inclusionai/ling-3.2-flash:free",
    "particle-ai/particle-1:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
]


HardwareProfile = Literal["low_vram", "standard", "high_vram"]


class OllamaSettings(BaseModel):
    """Settings for local unlimited inference via Ollama."""

    enabled: bool = True
    base_url: str = "http://localhost:11434"
    preferred_models: list[str] = Field(
        default_factory=lambda: ["qwen2.5vl:3b", "gemma3:4b"]
    )
    timeout_s: float = Field(default=180.0, gt=0)
    keep_alive: str = "10m"
    num_ctx: int = Field(default=3072, ge=512)
    num_predict: int = Field(default=400, ge=64)
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=400, ge=64)
    screenshot_max_width: int = Field(default=960, ge=320)


class CustomProviderSettings(BaseModel):
    """Settings for an additional OpenAI-compatible provider (e.g., Groq, Gemini, Mistral)."""

    name: str
    base_url: str
    api_key: str = ""
    models: list[str] = Field(default_factory=list)
    timeout_s: float = Field(default=30.0, gt=0)


class ModelRoute(BaseModel):
    """An ordered `(provider, model)` routing entry."""

    provider: str
    model: str


class OpenRouterSettings(BaseModel):
    """Settings for OpenRouter API access and model routing."""

    api_key: str = ""
    base_url: str = "https://openrouter.ai/api/v1"
    models: list[str] = Field(default_factory=lambda: list(DEFAULT_FREE_VISION_MODELS))
    timeout_s: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    requests_per_minute: int = Field(default=15, ge=1)


class AgentSettings(BaseModel):
    """Settings for the core observe-plan-act-verify agent loop."""

    max_steps: int = Field(default=25, ge=1)
    max_tasks_per_hour: int = Field(default=20, ge=1)
    step_delay_s: float = Field(default=0.15, ge=0.0)
    screenshot_max_width: int = Field(default=1024, ge=320)
    use_grid_overlay: bool = True
    confirm_dangerous: bool = True
    confirm_before_task: bool = False
    save_run_logs: bool = True


class InputSettings(BaseModel):
    """Settings for user input modality."""

    mode: Literal["voice", "text", "both"] = "both"


class VoiceSettings(BaseModel):
    """Settings for local speech-to-text (faster-whisper) and text-to-speech."""

    whisper_model: Literal[
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
        "medium",
        "medium.en",
        "large-v3",
    ] = "base.en"
    language: str = "en"
    device: str = "cpu"
    compute_type: str = "int8"
    model_dir: str = "models/whisper"
    push_to_talk_hotkey: str = "<ctrl>+<shift>+<space>"
    continuous_listening: bool = True
    wake_word: str | None = None
    tts_enabled: bool = True


class HotkeysSettings(BaseModel):
    """Global keyboard shortcut bindings."""

    emergency_stop: str = "<ctrl>+<alt>+<shift>+x"
    toggle_window: str = "<ctrl>+<alt>+s"
    push_to_talk: str = "<ctrl>+<shift>+<space>"


class UISettings(BaseModel):
    """Settings for the floating PySide6 UI."""

    theme: Literal["system", "dark", "light"] = "system"
    always_on_top: bool = True
    start_with_os: bool = False
    first_run_completed: bool = False


class SafetySettings(BaseModel):
    """Settings for action safety policies, privacy, and blocklists."""

    blocked_apps: list[str] = Field(default_factory=list)
    blocked_sites: list[str] = Field(default_factory=list)
    pause_on_sensitive_window: bool = True
    sensitive_window_patterns: list[str] = Field(
        default_factory=lambda: [
            "bank",
            "1password",
            "bitwarden",
            "lastpass",
            "keepass",
            "incognito",
            "inprivate",
            "password",
        ]
    )
    # Normalized [x1, y1, x2, y2] regions in 0..1000 to blur before sending screenshots
    blur_regions: list[list[int]] = Field(default_factory=list)
    rules_path: str = "safety_rules.yaml"


class Settings(BaseModel):
    """Root application settings for ScreenPilot."""

    hardware_profile: HardwareProfile = "low_vram"
    openrouter: OpenRouterSettings = Field(default_factory=OpenRouterSettings)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    custom_providers: list[CustomProviderSettings] = Field(default_factory=list)
    routes: list[ModelRoute] = Field(default_factory=list)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    input: InputSettings = Field(default_factory=InputSettings)
    voice: VoiceSettings = Field(default_factory=VoiceSettings)
    hotkeys: HotkeysSettings = Field(default_factory=HotkeysSettings)
    ui: UISettings = Field(default_factory=UISettings)
    safety: SafetySettings = Field(default_factory=SafetySettings)


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Apply environment variable overrides onto raw settings dictionary."""
    merged: dict[str, Any] = {
        section: dict(data.get(section) or {})
        for section in (
            "openrouter",
            "ollama",
            "agent",
            "input",
            "voice",
            "hotkeys",
            "ui",
            "safety",
        )
    }
    if "custom_providers" in data:
        merged["custom_providers"] = data["custom_providers"] or []
    if "routes" in data:
        merged["routes"] = data["routes"] or []

    if api_key := os.getenv("OPENROUTER_API_KEY"):
        merged["openrouter"]["api_key"] = api_key

    env_map: dict[str, tuple[str, str]] = {
        "SCREENPILOT_OPENROUTER_BASE_URL": ("openrouter", "base_url"),
        "SCREENPILOT_OPENROUTER_TIMEOUT_S": ("openrouter", "timeout_s"),
        "SCREENPILOT_OPENROUTER_MAX_RETRIES": ("openrouter", "max_retries"),
        "SCREENPILOT_OPENROUTER_REQUESTS_PER_MINUTE": ("openrouter", "requests_per_minute"),
        "SCREENPILOT_AGENT_MAX_STEPS": ("agent", "max_steps"),
        "SCREENPILOT_AGENT_STEP_DELAY_S": ("agent", "step_delay_s"),
        "SCREENPILOT_AGENT_SCREENSHOT_MAX_WIDTH": ("agent", "screenshot_max_width"),
        "SCREENPILOT_AGENT_USE_GRID_OVERLAY": ("agent", "use_grid_overlay"),
        "SCREENPILOT_AGENT_CONFIRM_DANGEROUS": ("agent", "confirm_dangerous"),
        "SCREENPILOT_AGENT_SAVE_RUN_LOGS": ("agent", "save_run_logs"),
        "SCREENPILOT_INPUT_MODE": ("input", "mode"),
        "SCREENPILOT_VOICE_WHISPER_MODEL": ("voice", "whisper_model"),
        "SCREENPILOT_VOICE_LANGUAGE": ("voice", "language"),
        "SCREENPILOT_VOICE_DEVICE": ("voice", "device"),
        "SCREENPILOT_VOICE_COMPUTE_TYPE": ("voice", "compute_type"),
        "SCREENPILOT_VOICE_PUSH_TO_TALK_HOTKEY": ("voice", "push_to_talk_hotkey"),
        "SCREENPILOT_VOICE_CONTINUOUS_LISTENING": ("voice", "continuous_listening"),
        "SCREENPILOT_VOICE_WAKE_WORD": ("voice", "wake_word"),
        "SCREENPILOT_VOICE_TTS_ENABLED": ("voice", "tts_enabled"),
        "SCREENPILOT_HOTKEYS_EMERGENCY_STOP": ("hotkeys", "emergency_stop"),
        "SCREENPILOT_HOTKEYS_TOGGLE_WINDOW": ("hotkeys", "toggle_window"),
        "SCREENPILOT_HOTKEYS_PUSH_TO_TALK": ("hotkeys", "push_to_talk"),
    }

    for env_var, (section, key) in env_map.items():
        if (val := os.getenv(env_var)) is not None:
            merged[section][key] = val

    return merged


def apply_hardware_profile(settings: Settings) -> Settings:
    """Apply hardware-profile defaults (e.g. `low_vram` for 4 GB VRAM / 8 GB RAM)."""
    if settings.hardware_profile == "low_vram":
        settings.voice.device = "cpu"
        settings.voice.compute_type = "int8"
        if not settings.ollama.preferred_models:
            settings.ollama.preferred_models = ["qwen2.5vl:3b", "gemma3:4b"]
    elif settings.hardware_profile == "high_vram":
        settings.ollama.screenshot_max_width = max(settings.ollama.screenshot_max_width, 1280)
        settings.ollama.num_ctx = max(settings.ollama.num_ctx, 4096)
    return settings


def load_settings(
    settings_path: str | Path = "settings.yaml",
    env_path: str | Path | None = ".env",
) -> Settings:
    """Load settings from YAML file and override with environment variables.

    Args:
        settings_path: Path to the YAML configuration file.
        env_path: Optional path to a `.env` file. Pass `None` to skip `.env` loading.

    Returns:
        Validated `Settings` instance.
    """
    if env_path is not None:
        load_dotenv(dotenv_path=env_path, override=False)

    raw_data: dict[str, Any] = {}
    path = Path(settings_path)
    if path.is_file():
        with path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                raw_data = loaded

    merged = _apply_env_overrides(raw_data)
    settings = apply_hardware_profile(Settings.model_validate(merged))
    if not settings.openrouter.api_key:
        settings.openrouter.api_key = load_api_key_from_keyring()
    return settings


_KEYRING_SERVICE = "screenpilot"
_KEYRING_USERNAME = "openrouter_api_key"


def load_api_key_from_keyring() -> str:
    """Load the OpenRouter API key from OS keyring if available."""
    try:
        import keyring

        val = keyring.get_password(_KEYRING_SERVICE, _KEYRING_USERNAME)
        return val or ""
    except Exception:
        return ""


def save_api_key(api_key: str, env_path: str | Path = ".env") -> str:
    """Persist OpenRouter API key to OS keyring, falling back to `.env` if unavailable.

    Returns:
        `'keyring'` or `'env'` indicating where the key was stored.
    """
    try:
        import keyring

        keyring.set_password(_KEYRING_SERVICE, _KEYRING_USERNAME, api_key)
        return "keyring"
    except Exception:
        path = Path(env_path)
        lines: list[str] = []
        if path.is_file():
            lines = path.read_text(encoding="utf-8").splitlines()
        filtered = [ln for ln in lines if not ln.startswith("OPENROUTER_API_KEY=")]
        filtered.append(f"OPENROUTER_API_KEY={api_key}")
        path.write_text("\n".join(filtered) + "\n", encoding="utf-8")
        return "env"


def save_settings(
    settings: Settings,
    settings_path: str | Path = "settings.yaml",
) -> None:
    """Save non-secret settings to `settings.yaml` (excludes API key)."""
    data = settings.model_dump(mode="json")
    if "openrouter" in data:
        data["openrouter"].pop("api_key", None)

    path = Path(settings_path)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
