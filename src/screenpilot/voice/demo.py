"""CLI demo for recording one utterance and printing the Whisper transcript and timing.

Run with: `python -m screenpilot.voice.demo`
"""

from __future__ import annotations

import sys
import threading
import time

import numpy as np

from screenpilot.config import load_settings
from screenpilot.voice.recorder import RecorderError, SoundDeviceRecorder
from screenpilot.voice.stt import SpeechToText
from screenpilot.voice.vad import VadSegmenter


def main() -> int:
    """Record one spoken utterance via VAD and transcribe it locally."""
    settings = load_settings()
    vad = VadSegmenter()
    recorder = SoundDeviceRecorder()
    stt = SpeechToText(settings.voice, on_status=lambda s: print(f"[STT] {s}"))

    done_event = threading.Event()
    captured: list[np.ndarray] = []

    def on_chunk(chunk: np.ndarray) -> None:
        if done_event.is_set():
            return
        utterances = vad.process_chunk(chunk)
        if utterances:
            captured.append(utterances[0])
            done_event.set()

    print("Speak now (waiting for utterance + 0.8s silence, max 30s)...")
    t_rec_start = time.perf_counter()
    try:
        recorder.start(on_chunk=on_chunk)
    except RecorderError as exc:
        print(f"Microphone error: {exc}", file=sys.stderr)
        return 1

    try:
        done_event.wait(timeout=32.0)
    finally:
        raw_audio = recorder.stop()
    rec_elapsed = time.perf_counter() - t_rec_start

    audio = captured[0] if captured else (vad.flush() or raw_audio)
    if audio.size == 0:
        print("No speech detected.")
        return 0

    t_stt_start = time.perf_counter()
    transcript = stt.transcribe(audio)
    stt_elapsed = time.perf_counter() - t_stt_start

    print(f"Transcript: {transcript!r}")
    print(f"Timing: record={rec_elapsed:.2f}s, transcribe={stt_elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
