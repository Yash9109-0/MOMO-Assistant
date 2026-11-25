"""Optional offline Text-to-Speech powered by pyttsx3 (interruptible)."""

from __future__ import annotations

import threading
from typing import Any

import pyttsx3
from loguru import logger


class TextToSpeech:
    """Non-blocking, interruptible offline TTS wrapper around `pyttsx3`."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._engine: Any | None = None
        self._thread: threading.Thread | None = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            self._engine = pyttsx3.init()
        return self._engine

    def speak(self, text: str) -> None:
        """Speak `text` asynchronously if TTS is enabled."""
        if not self.enabled or not text or not text.strip():
            return

        self.stop()

        def _run() -> None:
            try:
                with self._lock:
                    engine = self._get_engine()
                    engine.say(text)
                    engine.runAndWait()
            except Exception as exc:
                logger.warning("TTS playback failed: {}", exc)

        self._thread = threading.Thread(target=_run, name="screenpilot-tts", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Interrupt any ongoing speech immediately."""
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
