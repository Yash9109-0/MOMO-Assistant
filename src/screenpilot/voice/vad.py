"""Voice Activity Detection (VAD) segmentation using webrtcvad."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import webrtcvad


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert float32 `[-1.0, 1.0]` mono audio to signed 16-bit PCM bytes."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    return pcm16.tobytes()


class VadSegmenter:
    """Segments continuous audio into speech utterances.

    Starts recording on speech onset, stops after `silence_duration_s` (~0.8s)
    of trailing silence or `max_utterance_s` (30s), and discards clips shorter
    than `min_utterance_s` (0.3s).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        aggressiveness: int = 3,
        silence_duration_s: float = 0.45,
        min_utterance_s: float = 0.3,
        max_utterance_s: float = 30.0,
        min_rms: float = 0.008,
        speech_detector: Callable[[bytes, int], bool] | None = None,
    ) -> None:
        if frame_ms not in (10, 20, 30):
            raise ValueError("frame_ms must be 10, 20, or 30 for webrtcvad.")
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = (sample_rate * frame_ms) // 1000
        self.silence_frames_limit = max(1, round((silence_duration_s * 1000) / frame_ms))
        self.min_samples = round(min_utterance_s * sample_rate)
        self.max_samples = round(max_utterance_s * sample_rate)
        self.min_rms = min_rms

        self._vad = webrtcvad.Vad(aggressiveness)
        self._speech_detector = speech_detector or self._vad.is_speech

        self._pending = np.zeros(0, dtype=np.float32)
        self._in_speech = False
        self._utterance_chunks: list[np.ndarray] = []
        self._utterance_samples = 0
        self._speech_samples = 0
        self._silence_frames = 0

    def reset(self) -> None:
        """Clear internal VAD state and buffered audio."""
        self._pending = np.zeros(0, dtype=np.float32)
        self._in_speech = False
        self._utterance_chunks = []
        self._utterance_samples = 0
        self._speech_samples = 0
        self._silence_frames = 0

    def _emit_utterance(self) -> np.ndarray | None:
        if not self._utterance_chunks:
            self._in_speech = False
            self._utterance_samples = 0
            self._speech_samples = 0
            self._silence_frames = 0
            return None

        audio = np.concatenate(self._utterance_chunks).astype(np.float32)
        speech_samples = self._speech_samples
        self._in_speech = False
        self._utterance_chunks = []
        self._utterance_samples = 0
        self._speech_samples = 0
        self._silence_frames = 0

        if speech_samples < self.min_samples:
            return None
        return audio[: self.max_samples]

    def process_chunk(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Feed a float32 mono chunk and return any completed speech utterances."""
        if chunk.size == 0:
            return []

        buf = np.concatenate([self._pending, chunk.astype(np.float32)])
        completed: list[np.ndarray] = []

        offset = 0
        while offset + self.frame_samples <= len(buf):
            frame = buf[offset : offset + self.frame_samples]
            offset += self.frame_samples
            rms = float(np.sqrt(np.mean(np.square(frame))))
            is_speech = (
                rms >= self.min_rms
                and self._speech_detector(float32_to_pcm16(frame), self.sample_rate)
            )

            if is_speech:
                self._in_speech = True
                self._silence_frames = 0
                self._utterance_chunks.append(frame)
                self._utterance_samples += len(frame)
                self._speech_samples += len(frame)
                if self._utterance_samples >= self.max_samples:
                    if (utt := self._emit_utterance()) is not None:
                        completed.append(utt)
            elif self._in_speech:
                self._utterance_chunks.append(frame)
                self._utterance_samples += len(frame)
                self._silence_frames += 1
                if (
                    self._silence_frames >= self.silence_frames_limit
                    or self._utterance_samples >= self.max_samples
                ):
                    if (utt := self._emit_utterance()) is not None:
                        completed.append(utt)

        self._pending = buf[offset:]
        return completed

    def flush(self) -> np.ndarray | None:
        """Flush any in-progress utterance (e.g., on push-to-talk release)."""
        if self._in_speech and self._pending.size > 0:
            self._utterance_chunks.append(self._pending)
            self._utterance_samples += len(self._pending)
        self._pending = np.zeros(0, dtype=np.float32)
        return self._emit_utterance()
