"""Local CPU Speech-to-Text powered by faster-whisper."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
from faster_whisper import WhisperModel

from screenpilot.config import VoiceSettings

_ARTIFACT_RE = re.compile(
    r"\[(?:BLANK_AUDIO|MUSIC|APPLAUSE|LAUGHTER|SILENCE|NOISE)\]"
    r"|\((?:silence|music|applause)\)"
    r"|<\|[^|>]+\|>",
    re.IGNORECASE,
)

_HALLUCINATED_PHRASES: tuple[str, ...] = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subtitles by",
    "amara.org",
)


def clean_transcript(text: str) -> str:
    """Trim whitespace, strip blank/noise tags, and suppress silence hallucinations."""
    cleaned = _ARTIFACT_RE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""

    lowered = cleaned.lower().strip(" .!,?")
    if lowered in _HALLUCINATED_PHRASES:
        return ""

    # Collapse consecutive identical words repeated 4+ times (e.g., "you you you you")
    words = cleaned.split()
    deduped: list[str] = []
    run_word = ""
    run_count = 0
    for word in words:
        norm = word.lower().strip(".,!?")
        if norm == run_word:
            run_count += 1
        else:
            run_word = norm
            run_count = 1
        if run_count <= 2:
            deduped.append(word)

    result = " ".join(deduped).strip()
    if result.lower().strip(" .!,?") in _HALLUCINATED_PHRASES:
        return ""
    return result


class SpeechToText:
    """Lazy-loading local `faster-whisper` transcriber."""

    def __init__(
        self,
        settings: VoiceSettings | None = None,
        *,
        on_status: Callable[[str], None] | None = None,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._settings = settings or VoiceSettings()
        self._on_status = on_status
        self._model_factory = model_factory or WhisperModel
        self._model: Any | None = None
        self._lock = threading.Lock()
        self._loading_thread: threading.Thread | None = None

    @property
    def is_ready(self) -> bool:
        """Whether the Whisper model has finished loading."""
        return self._model is not None

    def _emit_status(self, status: str) -> None:
        if self._on_status is not None:
            self._on_status(status)

    def _ensure_model(self) -> Any:
        with self._lock:
            if self._model is None:
                self._emit_status("downloading model")
                try:
                    self._model = self._model_factory(
                        self._settings.whisper_model,
                        device=self._settings.device,
                        compute_type=self._settings.compute_type,
                        download_root=self._settings.model_dir,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to load Whisper model {self._settings.whisper_model!r} "
                        f"(cache dir: {self._settings.model_dir}). "
                        "If you are offline on first run, connect to the internet once to "
                        f"download the model. Details: {exc}"
                    ) from exc
                self._emit_status("ready")
            return self._model

    def preload_async(self) -> None:
        """Start loading the Whisper model in a background thread."""
        if self._model is not None:
            return
        if self._loading_thread is not None and self._loading_thread.is_alive():
            return

        def _worker() -> None:
            try:
                self._ensure_model()
            except Exception as exc:
                self._emit_status(f"error: {exc}")

        self._loading_thread = threading.Thread(target=_worker, name="whisper-loader", daemon=True)
        self._loading_thread.start()

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe float32 mono 16 kHz audio to cleaned text."""
        if audio.size == 0:
            return ""

        model = self._ensure_model()
        language = None if self._settings.language == "auto" else self._settings.language
        segments, _info = model.transcribe(
            audio.astype(np.float32),
            language=language,
            beam_size=1,
            vad_filter=True,
            initial_prompt=(
                "Hey Momo, open Spotify, open Chrome, open calculator, "
                "search, click, type, stop, yes, no."
            ),
        )
        raw_text = " ".join(getattr(seg, "text", "") for seg in segments)
        return clean_transcript(raw_text)
