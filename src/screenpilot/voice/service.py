"""Background voice service coordinating recording, VAD, STT, wake word, and commands."""

from __future__ import annotations

import difflib
import re
import threading
from collections.abc import Callable
from typing import Literal

import numpy as np
from loguru import logger

from screenpilot.config import HotkeysSettings, VoiceSettings
from screenpilot.voice.hotkeys import HotkeyManager
from screenpilot.voice.recorder import AudioRecorder, RecorderError, SoundDeviceRecorder
from screenpilot.voice.stt import SpeechToText
from screenpilot.voice.vad import VadSegmenter

VoiceMode = Literal["push_to_talk", "toggle", "continuous"]
LocalCommand = Literal["stop", "cancel", "pause", "resume", "yes", "no"]

_LOCAL_COMMANDS: dict[str, LocalCommand] = {
    "stop": "stop",
    "cancel": "cancel",
    "pause": "pause",
    "resume": "resume",
    "yes": "yes",
    "no": "no",
}


def parse_local_command(text: str) -> LocalCommand | None:
    """Match a short local control command before forwarding to the agent."""
    normalized = re.sub(r"[^\w\s]", "", text).strip().lower()
    return _LOCAL_COMMANDS.get(normalized)


_MOMO_ALIASES: frozenset[str] = frozenset({"momo", "moumo", "mumu", "moma", "mama", "moo"})


def _token_matches(spoken: str, target: str) -> bool:
    s = re.sub(r"[^\w]", "", spoken).lower()
    t = re.sub(r"[^\w]", "", target).lower()
    if not s or not t:
        return False
    if s == t:
        return True
    if t == "momo" and s in _MOMO_ALIASES:
        return True
    if t in ("hey", "hi") and s in ("hey", "hi", "he", "ok", "okay"):
        return True
    return difflib.SequenceMatcher(None, s, t).ratio() >= 0.72


def apply_wake_word_filter(text: str, wake_word: str | None) -> str | None:
    """In continuous mode, require `wake_word` prefix and strip it from the command.

    Tolerates punctuation and minor Whisper phonetic variations
    (e.g. `"Hey, moumo, open Spotify"` or `"He mo mo ..."` matches `"hey momo"`).
    Returns `None` if `wake_word` is configured and not present at the start of `text`.
    """
    cleaned = text.strip()
    if not cleaned:
        return None
    if not wake_word or not wake_word.strip():
        return cleaned

    normalized = re.sub(r"\bmo[\s-]+mo\b", "momo", cleaned, flags=re.IGNORECASE)
    target_tokens = wake_word.strip().lower().split()
    word_matches = list(re.finditer(r"[^\s,.:;!?-]+", normalized))
    if len(word_matches) < len(target_tokens):
        return None

    for match_obj, target in zip(word_matches, target_tokens, strict=False):
        if not _token_matches(match_obj.group(0), target):
            return None

    end_idx = word_matches[len(target_tokens) - 1].end()
    remainder = normalized[end_idx:].lstrip(" ,.:;!?-")
    return remainder if remainder else None


class VoiceService:
    """Runs voice capture, VAD segmentation, and Whisper STT off the UI thread."""

    def __init__(
        self,
        voice_settings: VoiceSettings | None = None,
        hotkeys_settings: HotkeysSettings | None = None,
        *,
        recorder: AudioRecorder | None = None,
        stt: SpeechToText | None = None,
        vad: VadSegmenter | None = None,
        enable_hotkeys: bool = True,
        is_speaking_fn: Callable[[], bool] | None = None,
        on_listening: Callable[[bool], None] | None = None,
        on_transcribing: Callable[[bool], None] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_command: Callable[[LocalCommand], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_emergency_stop: Callable[[], None] | None = None,
        on_toggle_window: Callable[[], None] | None = None,
    ) -> None:
        self._voice_settings = voice_settings or VoiceSettings()
        self._hotkeys_settings = hotkeys_settings or HotkeysSettings()
        self._recorder: AudioRecorder = recorder or SoundDeviceRecorder()
        self._vad = vad or VadSegmenter()
        self._is_speaking_fn = is_speaking_fn
        self._on_listening = on_listening
        self._on_transcribing = on_transcribing
        self._on_text = on_text
        self._on_command = on_command
        self._on_status = on_status
        self._on_error = on_error
        self._on_emergency_stop = on_emergency_stop
        self._on_toggle_window = on_toggle_window

        self._stt = stt or SpeechToText(self._voice_settings, on_status=self._emit_status)
        self._mode: VoiceMode = (
            "continuous" if self._voice_settings.continuous_listening else "push_to_talk"
        )
        self._running = False
        self._listening = False
        self._lock = threading.Lock()
        self._transcribe_lock = threading.Lock()
        self._hotkeys: HotkeyManager | None = None

        if enable_hotkeys:
            self._hotkeys = HotkeyManager(
                emergency_stop=self._hotkeys_settings.emergency_stop,
                toggle_window=self._hotkeys_settings.toggle_window,
                push_to_talk=self._voice_settings.push_to_talk_hotkey,
                on_emergency_stop=self._on_emergency_stop,
                on_toggle_window=self._on_toggle_window,
                on_ptt_press=self._handle_ptt_press,
                on_ptt_release=self._handle_ptt_release,
            )

    @property
    def mode(self) -> VoiceMode:
        """Current voice capture mode."""
        return self._mode

    @property
    def is_listening(self) -> bool:
        """Whether the microphone is actively capturing."""
        return self._listening

    def _emit_status(self, status: str) -> None:
        if self._on_status is not None:
            self._on_status(status)

    def _emit_error(self, message: str) -> None:
        logger.warning("VoiceService error: {}", message)
        if self._on_error is not None:
            self._on_error(message)

    def _set_listening(self, active: bool) -> None:
        self._listening = active
        if self._on_listening is not None:
            self._on_listening(active)

    def start(self) -> None:
        """Start background model loading, hotkeys, and continuous listening if enabled."""
        self._running = True
        self._stt.preload_async()
        if self._hotkeys is not None:
            self._hotkeys.start()
        if self._mode == "continuous":
            self._start_listening()

    def stop(self) -> None:
        """Stop listening and release hotkeys."""
        self._running = False
        self._stop_listening(transcribe=False)
        if self._hotkeys is not None:
            self._hotkeys.stop()

    def set_mode(self, mode: VoiceMode) -> None:
        """Switch between `'push_to_talk'`, `'toggle'`, and `'continuous'` modes."""
        self._mode = mode
        if not self._running:
            return
        if mode == "continuous":
            self._start_listening()
        elif self._listening:
            self._stop_listening(transcribe=False)

    def _handle_ptt_press(self) -> None:
        if not self._running:
            return
        if self._mode == "push_to_talk":
            self._start_listening()
        elif self._mode == "toggle":
            if self._listening:
                self._stop_listening(transcribe=True)
            else:
                self._start_listening()

    def _handle_ptt_release(self) -> None:
        if self._running and self._mode == "push_to_talk" and self._listening:
            self._stop_listening(transcribe=True)

    def _start_listening(self) -> None:
        with self._lock:
            if self._listening:
                return
            self._vad.reset()
            try:
                on_chunk = self._on_continuous_chunk if self._mode == "continuous" else None
                self._recorder.start(on_chunk=on_chunk)
                self._set_listening(True)
            except RecorderError as exc:
                self._emit_error(str(exc))

    def _stop_listening(self, *, transcribe: bool) -> None:
        with self._lock:
            if not self._listening:
                return
            audio = self._recorder.stop()
            self._set_listening(False)

        if transcribe and audio.size > 0:
            self._transcribe_async(audio, apply_wake=False)

    def _on_continuous_chunk(self, chunk: np.ndarray) -> None:
        if self._is_speaking_fn is not None and self._is_speaking_fn():
            self._vad.reset()
            return
        for utterance in self._vad.process_chunk(chunk):
            self._transcribe_async(utterance, apply_wake=True)

    def _transcribe_async(self, audio: np.ndarray, *, apply_wake: bool) -> None:
        def _worker() -> None:
            with self._transcribe_lock:
                if self._on_transcribing is not None:
                    self._on_transcribing(True)
                try:
                    text = self._stt.transcribe(audio)
                    self.handle_transcript(text, apply_wake=apply_wake)
                except Exception as exc:
                    self._emit_error(f"Transcription failed: {exc}")
                finally:
                    if self._on_transcribing is not None:
                        self._on_transcribing(False)

        threading.Thread(target=_worker, name="voice-stt", daemon=True).start()

    def handle_transcript(self, text: str, *, apply_wake: bool = False) -> None:
        """Process a transcribed utterance: check local commands and wake-word filter."""
        cleaned = text.strip()
        if not cleaned:
            return
        logger.info("Voice heard: {!r}", cleaned)

        if cmd := parse_local_command(cleaned):
            if self._on_command is not None:
                self._on_command(cmd)
            return

        if apply_wake:
            filtered = apply_wake_word_filter(cleaned, self._voice_settings.wake_word)
            if filtered is None:
                return
            cleaned = filtered
            if cmd := parse_local_command(cleaned):
                if self._on_command is not None:
                    self._on_command(cmd)
                return

        if self._on_text is not None:
            self._on_text(cleaned)
