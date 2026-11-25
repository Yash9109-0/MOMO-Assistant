"""Screen capture using mss and Pillow."""

from __future__ import annotations

import base64
import io
import sys
import time
from dataclasses import dataclass
from typing import Protocol

import mss
import pyautogui
from mss.exception import ScreenShotError
from PIL import Image

from screenpilot.config import load_settings


class ScreenCaptureUnavailableError(RuntimeError):
    """Raised when screen capture is blocked (locked screen, UAC, screensaver, Wayland)."""


@dataclass(slots=True)
class CapturedFrame:
    """Represents a captured screen or region image with coordinate metadata."""

    image: Image.Image
    original_size: tuple[int, int]
    scaled_size: tuple[int, int]
    monitor_offset: tuple[int, int]
    scale_factor: float
    timestamp: float

    @property
    def downscale_factor(self) -> float:
        """Ratio of scaled width to original captured width."""
        if self.original_size[0] == 0:
            return 1.0
        return self.scaled_size[0] / self.original_size[0]

    def to_base64_jpeg(self, quality: int = 80) -> str:
        """Encode the frame image as a base64 JPEG string."""
        rgb_image = self.image.convert("RGB")
        buffer = io.BytesIO()
        rgb_image.save(buffer, format="JPEG", quality=quality, optimize=True)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def to_data_url(self, quality: int = 80) -> str:
        """Return a data URL suitable for OpenRouter vision chat payloads."""
        return f"data:image/jpeg;base64,{self.to_base64_jpeg(quality=quality)}"


class ScreenCapturer(Protocol):
    """Protocol for screen capture implementations (allows mocking in tests)."""

    def capture_screen(self, monitor_index: int | None = None) -> CapturedFrame:
        """Capture a full monitor."""
        ...

    def capture_region(self, box: tuple[int, int, int, int]) -> CapturedFrame:
        """Capture a specific screen region `(left, top, width, height)`."""
        ...


def _detect_scale_factor(monitor: dict[str, int], raw_width: int) -> float:
    """Detect physical-to-logical scale factor for the active platform.

    On macOS Retina displays, `mss` returns physical backing pixels while
    `monitor["width"]` (from CGDisplayBounds) is in logical points.
    On Windows (DPI-aware via mss/Qt) and Linux X11, both capture and input
    operate in the same pixel space, so scale_factor is 1.0.
    """
    if sys.platform == "darwin":
        logical_width = monitor.get("width", 0)
        if logical_width > 0 and raw_width > logical_width:
            return raw_width / logical_width
    return 1.0


def _downscale_image(image: Image.Image, max_width: int) -> Image.Image:
    """Downscale an image proportionally if its width exceeds `max_width`."""
    orig_w, orig_h = image.size
    if orig_w <= max_width or max_width <= 0:
        return image
    ratio = max_width / orig_w
    new_h = max(1, round(orig_h * ratio))
    return image.resize((max_width, new_h), Image.Resampling.LANCZOS)


def _find_monitor_under_cursor(monitors: list[dict[str, int]]) -> int:
    """Return the 1-based monitor index containing the mouse cursor, or 1."""
    if len(monitors) <= 1:
        return 0
    try:
        cx, cy = pyautogui.position()
    except Exception:
        return 1

    for idx, mon in enumerate(monitors[1:], start=1):
        left = mon["left"]
        top = mon["top"]
        right = left + mon["width"]
        bottom = top + mon["height"]
        if left <= cx < right and top <= cy < bottom:
            return idx
    return 1


def _resolve_max_width(max_width: int | None) -> int:
    """Resolve screenshot max width from argument or configuration."""
    if max_width is not None:
        return max_width
    try:
        return load_settings().agent.screenshot_max_width
    except Exception:
        return 1280


class MssScreenCapturer:
    """`mss`-backed screen capturer supporting multi-monitor and region crops."""

    def __init__(self, max_width: int | None = None, default_to_cursor: bool = True) -> None:
        self.max_width = max_width
        self.default_to_cursor = default_to_cursor

    def capture_screen(self, monitor_index: int | None = None) -> CapturedFrame:
        """Capture a monitor using `mss` and downscale to configured max width."""
        target_max_width = _resolve_max_width(self.max_width)
        with mss.mss() as sct:
            monitors = sct.monitors
            if monitor_index is None:
                idx = _find_monitor_under_cursor(monitors) if self.default_to_cursor else 1
            else:
                idx = monitor_index

            if idx < 0 or idx >= len(monitors):
                raise ValueError(
                    f"Invalid monitor_index {idx}; available range is 0..{len(monitors) - 1}."
                )

            mon = monitors[idx]
            try:
                shot = sct.grab(mon)
            except ScreenShotError as exc:
                raise ScreenCaptureUnavailableError(
                    "Screen capture failed (screen locked, screensaver/UAC active, or "
                    f"display permission missing): {exc}"
                ) from exc
            raw_image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            original_size = raw_image.size
            scale_factor = _detect_scale_factor(mon, original_size[0])
            scaled_image = _downscale_image(raw_image, target_max_width)

            return CapturedFrame(
                image=scaled_image,
                original_size=original_size,
                scaled_size=scaled_image.size,
                monitor_offset=(int(mon["left"]), int(mon["top"])),
                scale_factor=scale_factor,
                timestamp=time.time(),
            )

    def capture_region(self, box: tuple[int, int, int, int]) -> CapturedFrame:
        """Capture a specific region `(left, top, width, height)` using `mss`."""
        left, top, width, height = box
        if width <= 0 or height <= 0:
            raise ValueError(f"Region width and height must be positive, got {box}.")

        target_max_width = _resolve_max_width(self.max_width)
        region = {"left": left, "top": top, "width": width, "height": height}
        with mss.mss() as sct:
            shot = sct.grab(region)
            raw_image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            original_size = raw_image.size
            scale_factor = _detect_scale_factor(region, original_size[0])
            scaled_image = _downscale_image(raw_image, target_max_width)

            return CapturedFrame(
                image=scaled_image,
                original_size=original_size,
                scaled_size=scaled_image.size,
                monitor_offset=(int(left), int(top)),
                scale_factor=scale_factor,
                timestamp=time.time(),
            )


def capture_screen(
    monitor_index: int | None = None,
    max_width: int | None = None,
    default_to_cursor: bool = True,
) -> CapturedFrame:
    """Capture a monitor screenshot using `MssScreenCapturer`."""
    capturer = MssScreenCapturer(
        max_width=max_width,
        default_to_cursor=default_to_cursor,
    )
    return capturer.capture_screen(monitor_index=monitor_index)


def capture_region(
    box: tuple[int, int, int, int],
    max_width: int | None = None,
) -> CapturedFrame:
    """Capture a screen region `(left, top, width, height)` using `MssScreenCapturer`."""
    return MssScreenCapturer(max_width=max_width).capture_region(box)
