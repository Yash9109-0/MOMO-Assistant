"""Microphone audio capture using sounddevice at 16 kHz mono."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import sounddevice as sd


class RecorderError(RuntimeError):
    """Base error for microphone recording failures."""


class NoMicrophoneError(RecorderError):
    """Raised when no audio input device is available."""


class MicrophonePermissionError(RecorderError):
    """Raised when OS microphone permission is denied."""


@dataclass(slots=True, frozen=True)
class InputDeviceInfo:
    """Metadata describing an audio input device."""

    index: int
    name: str
    max_input_channels: int
    default_samplerate: float


class AudioRecorder(Protocol):
    """Protocol for audio input recorders (allows mocking in tests)."""

    @property
    def sample_rate(self) -> int: ...

    def start(self, on_chunk: Callable[[np.ndarray], None] | None = None) -> None: ...

    def stop(self) -> np.ndarray: ...


def list_input_devices() -> list[InputDeviceInfo]:
    """Return all available audio input devices."""
    try:
        devices = sd.query_devices()
    except Exception as exc:
        raise RecorderError(f"Failed to query audio devices: {exc}") from exc

    result: list[InputDeviceInfo] = []
    for idx, dev in enumerate(devices):
        max_ch = int(dev.get("max_input_channels", 0))
        if max_ch > 0:
            result.append(
                InputDeviceInfo(
                    index=idx,
                    name=str(dev.get("name", f"Device {idx}")),
                    max_input_channels=max_ch,
                    default_samplerate=float(dev.get("default_samplerate", 16000.0)),
                )
            )
    return result


def select_input_device(name_or_index: str | int | None = None) -> int | None:
    """Resolve an input device index by index or substring match."""
    devices = list_input_devices()
    if not devices:
        raise NoMicrophoneError("No microphone/input device found on this system.")

    if name_or_index is None:
        try:
            default_in = sd.default.device[0]
            if isinstance(default_in, int) and default_in >= 0:
                return default_in
        except Exception:
            pass
        return devices[0].index

    if isinstance(name_or_index, int):
        for dev in devices:
            if dev.index == name_or_index:
                return dev.index
        raise NoMicrophoneError(f"Input device index {name_or_index} not found.")

    needle = name_or_index.strip().lower()
    for dev in devices:
        if needle in dev.name.lower():
            return dev.index
    raise NoMicrophoneError(f"No input device matching {name_or_index!r} found.")


class SoundDeviceRecorder:
    """`sounddevice`-backed 16 kHz mono microphone recorder."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        device: str | int | None = None,
        blocksize: int = 480,
    ) -> None:
        self._sample_rate = sample_rate
        self.channels = channels
        self.device = device
        self.blocksize = blocksize
        self._stream: sd.InputStream | None = None
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._on_chunk: Callable[[np.ndarray], None] | None = None

    @property
    def sample_rate(self) -> int:
        """Recording sample rate in Hz."""
        return self._sample_rate

    def _callback(
        self,
        indata: np.ndarray,
        _frames: int,
        _time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        _ = status
        mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        with self._lock:
            self._chunks.append(mono)
        if self._on_chunk is not None:
            self._on_chunk(mono)

    def start(self, on_chunk: Callable[[np.ndarray], None] | None = None) -> None:
        """Start capturing microphone audio."""
        if self._stream is not None:
            return

        device_idx = select_input_device(self.device)
        with self._lock:
            self._chunks = []
        self._on_chunk = on_chunk

        try:
            self._stream = sd.InputStream(
                samplerate=self._sample_rate,
                channels=self.channels,
                dtype="float32",
                device=device_idx,
                blocksize=self.blocksize,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            msg = str(exc).lower()
            if "permission" in msg or "denied" in msg or "not authorized" in msg:
                raise MicrophonePermissionError(
                    "Microphone permission denied. Grant microphone access in OS settings "
                    "(macOS: System Settings -> Privacy & Security -> Microphone)."
                ) from exc
            if "device" in msg or "unavailable" in msg or "invalid" in msg:
                raise NoMicrophoneError(f"Microphone unavailable: {exc}") from exc
            raise RecorderError(f"Failed to start microphone capture: {exc}") from exc

    def stop(self) -> np.ndarray:
        """Stop capturing and return concatenated float32 mono audio."""
        stream = self._stream
        self._stream = None
        self._on_chunk = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            audio = np.concatenate(self._chunks).astype(np.float32)
            self._chunks = []
            return audio
