"""Unit tests for the ScreenPilot voice layer (VAD, STT, wake-word, commands, service)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from screenpilot.config import VoiceSettings
from screenpilot.voice.service import (
    VoiceService,
    apply_wake_word_filter,
    parse_local_command,
)
from screenpilot.voice.stt import SpeechToText, clean_transcript
from screenpilot.voice.vad import VadSegmenter


def _tone(seconds: float, freq: float = 440.0, amp: float = 0.5, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, seconds, round(seconds * sr), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _silence(seconds: float, sr: int = 16000) -> np.ndarray:
    return np.zeros(round(seconds * sr), dtype=np.float32)


def test_vad_segmentation_synthetic_audio() -> None:
    """VAD segments speech + 0.8s trailing silence and ignores clips < 0.3s."""

    def energy_detector(pcm16: bytes, _sr: int) -> bool:
        samples = np.frombuffer(pcm16, dtype=np.int16)
        return float(np.abs(samples).mean()) > 1000.0

    vad = VadSegmenter(
        silence_duration_s=0.8,
        min_utterance_s=0.3,
        max_utterance_s=30.0,
        speech_detector=energy_detector,
    )

    # Short 0.15s blip followed by 1.0s silence should be ignored
    blip = np.concatenate([_tone(0.15), _silence(1.0)])
    assert vad.process_chunk(blip) == []

    # Real 0.6s utterance followed by 0.9s silence should emit 1 segment
    utterance = np.concatenate([_silence(0.2), _tone(0.6), _silence(0.9)])
    segments = vad.process_chunk(utterance)
    assert len(segments) == 1
    assert len(segments[0]) >= round(0.6 * 16000)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  hello world  ", "hello world"),
        ("[BLANK_AUDIO]", ""),
        ("Thank you for watching.", ""),
        ("okay [MUSIC] open notepad", "okay open notepad"),
        ("you you you you you", "you you"),
    ],
)
def test_hallucination_and_artifact_filter(raw: str, expected: str) -> None:
    """clean_transcript strips blank/noise artifacts and silence hallucinations."""
    assert clean_transcript(raw) == expected


def test_stt_lazy_load_and_transcribe() -> None:
    """SpeechToText lazy-loads model with status callbacks and cleans output."""
    statuses: list[str] = []

    class FakeModel:
        def transcribe(self, audio: np.ndarray, **_kwargs: object) -> tuple[list[object], object]:
            assert audio.size > 0
            return [SimpleNamespace(text="  [BLANK_AUDIO] open calculator  ")], None

    stt = SpeechToText(
        VoiceSettings(whisper_model="tiny.en", language="en"),
        on_status=statuses.append,
        model_factory=lambda *_args, **_kwargs: FakeModel(),
    )
    assert stt.is_ready is False
    text = stt.transcribe(_tone(0.5))
    assert stt.is_ready is True
    assert text == "open calculator"
    assert statuses == ["downloading model", "ready"]


def test_wake_word_filter() -> None:
    """Continuous mode only passes transcripts starting with the configured wake word."""
    assert apply_wake_word_filter("Hey Pilot, open settings", "hey pilot") == "open settings"
    assert apply_wake_word_filter("Hey Momo, open Spotify", "hey momo") == "open Spotify"
    assert apply_wake_word_filter("Hey, Momo, open Spotify", "hey momo") == "open Spotify"
    assert apply_wake_word_filter("He mo mo open Chrome", "hey momo") == "open Chrome"
    assert apply_wake_word_filter("random background conversation", "hey momo") is None
    assert apply_wake_word_filter("hey momo", "hey momo") is None
    assert apply_wake_word_filter("open settings", None) == "open settings"


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("Stop", "stop"),
        ("cancel.", "cancel"),
        ("PAUSE!", "pause"),
        ("resume", "resume"),
        ("Yes", "yes"),
        ("no", "no"),
        ("stop the music", None),
    ],
)
def test_local_voice_commands(phrase: str, expected: str | None) -> None:
    """Local control commands are intercepted before forwarding to the agent."""
    assert parse_local_command(phrase) == expected


def test_voice_service_routing() -> None:
    """VoiceService routes local commands vs wake-word-filtered text to callbacks."""
    received_text: list[str] = []
    received_cmds: list[str] = []

    service = VoiceService(
        VoiceSettings(wake_word="hey pilot"),
        enable_hotkeys=False,
        on_text=received_text.append,
        on_command=received_cmds.append,
    )

    service.handle_transcript("stop", apply_wake=True)
    service.handle_transcript("just chatting", apply_wake=True)
    service.handle_transcript("Hey Pilot, open browser", apply_wake=True)

    assert received_cmds == ["stop"]
    assert received_text == ["open browser"]
