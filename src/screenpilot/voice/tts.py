"""Optional offline Text-to-Speech powered by pyttsx3 (queued and interruptible)."""

from __future__ import annotations

import queue
import sys
import threading
from typing import Any

import pyttsx3
from loguru import logger


class TextToSpeech:
    """Non-blocking, queued, interruptible offline TTS wrapper around `pyttsx3`."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._engine: Any | None = None
        self._queue: queue.Queue[str] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._speaking = False

    @property
    def is_speaking(self) -> bool:
        """Whether TTS is currently speaking or has queued speech."""
        return self._speaking or not self._queue.empty()

    def _ensure_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return

        def _loop() -> None:
            if sys.platform.startswith("win"):
                try:
                    import pythoncom  # type: ignore[import-untyped]

                    pythoncom.CoInitialize()
                except Exception:
                    pass
            try:
                while True:
                    text = self._queue.get()
                    self._speaking = True
                    try:
                        with self._lock:
                            engine = pyttsx3.init()
                            self._engine = engine
                            engine.say(text)
                            engine.runAndWait()
                            engine.stop()
                    except Exception as exc:
                        logger.warning("TTS playback failed: {}", exc)
                    finally:
                        self._engine = None
                        self._speaking = False
                        self._queue.task_done()
            finally:
                if sys.platform.startswith("win"):
                    try:
                        import pythoncom  # type: ignore[import-untyped]

                        pythoncom.CoUninitialize()
                    except Exception:
                        pass

        self._worker = threading.Thread(target=_loop, name="screenpilot-tts", daemon=True)
        self._worker.start()

    def speak(self, text: str) -> None:
        """Queue `text` for asynchronous speech if TTS is enabled."""
        if not self.enabled or not text or not text.strip():
            return
        self._ensure_worker()
        self._queue.put(text.strip())

    def stop(self) -> None:
        """Clear pending speech and interrupt any ongoing utterance immediately."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
        self._speaking = False
        if self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass
