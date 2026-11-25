"""Coordinate conversion between normalized [0, 1000] model space and OS screen space.

Coordinate Spaces & Platform Handling
-------------------------------------
The vision model always outputs normalized integer coordinates `(x, y)` in `[0, 1000]`,
where `(0, 0)` is the top-left of the image it was shown and `(1000, 1000)` is the
bottom-right.

Converting from normalized coordinates back to OS screen coordinates (`pyautogui`)
accounts for three transformations:

1. **Image downscaling** (`scaled_size` -> `original_size`):
   `CapturedFrame.image` is downscaled to `<= screenshot_max_width` to reduce payload
   size. Normalized `[0, 1000]` coordinates map proportionally onto `original_size`
   (physical captured pixels).

2. **Platform DPI / Retina scaling** (`scale_factor`):
   - **Windows**: `mss` and `PySide6` enable Per-Monitor DPI awareness on the process,
     so `mss` captures physical pixels and `pyautogui` (`SetCursorPos`) also accepts
     physical pixels (`scale_factor = 1.0`). If a frame is captured in a DPI-unaware
     context where `pyautogui` uses virtualized logical coordinates, `scale_factor`
     (e.g., `1.5` or `2.0`) divides physical offsets into logical coordinates.
   - **macOS (Retina)**: `mss` captures the CoreGraphics backing store in physical
     pixels (typically `2.0x` on Retina), whereas `CGDisplayBounds` (`monitor_offset`)
     and `pyautogui` (`CGEventCreateMouseEvent`) operate in logical points. Dividing the
     physical pixel offset by `scale_factor` converts physical pixels to logical points.
   - **Linux (X11)**: `mss` (`XGetImage`) and `pyautogui` (`XTest`) both operate in X11
     framebuffer pixels, so `scale_factor = 1.0`.

3. **Multi-monitor offset** (`monitor_offset = (left, top)`):
   Added after scaling so coordinates on secondary monitors (including negative offsets
   left/above the primary display) map to the exact global desktop coordinate.
"""

from __future__ import annotations

from screenpilot.screen.capture import CapturedFrame

NORMALIZED_MAX = 1000.0


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp `value` to `[low, high]`."""
    return max(low, min(high, value))


def normalized_to_screen(x: int | float, y: int | float, frame: CapturedFrame) -> tuple[int, int]:
    """Convert normalized `[0, 1000]` image coordinates to absolute OS screen coordinates.

    Args:
        x: Normalized horizontal coordinate in `[0, 1000]`.
        y: Normalized vertical coordinate in `[0, 1000]`.
        frame: The `CapturedFrame` the model observed.

    Returns:
        `(screen_x, screen_y)` in absolute OS screen coordinates for `pyautogui`.
    """
    if frame.scale_factor <= 0:
        raise ValueError(f"frame.scale_factor must be positive, got {frame.scale_factor}")

    nx = _clamp(float(x), 0.0, NORMALIZED_MAX)
    ny = _clamp(float(y), 0.0, NORMALIZED_MAX)

    orig_w, orig_h = frame.original_size
    phys_x = (nx / NORMALIZED_MAX) * orig_w
    phys_y = (ny / NORMALIZED_MAX) * orig_h

    rel_screen_x = phys_x / frame.scale_factor
    rel_screen_y = phys_y / frame.scale_factor

    offset_x, offset_y = frame.monitor_offset
    return round(offset_x + rel_screen_x), round(offset_y + rel_screen_y)


def screen_to_normalized(
    screen_x: int | float, screen_y: int | float, frame: CapturedFrame
) -> tuple[int, int]:
    """Convert absolute OS screen coordinates to normalized `[0, 1000]` coordinates.

    Args:
        screen_x: Absolute horizontal OS screen coordinate.
        screen_y: Absolute vertical OS screen coordinate.
        frame: The `CapturedFrame` to project onto.

    Returns:
        `(norm_x, norm_y)` clamped to `[0, 1000]`.
    """
    if frame.scale_factor <= 0:
        raise ValueError(f"frame.scale_factor must be positive, got {frame.scale_factor}")

    orig_w, orig_h = frame.original_size
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"frame.original_size must be positive, got {frame.original_size}")

    offset_x, offset_y = frame.monitor_offset
    phys_x = (float(screen_x) - offset_x) * frame.scale_factor
    phys_y = (float(screen_y) - offset_y) * frame.scale_factor

    norm_x = round(_clamp((phys_x / orig_w) * NORMALIZED_MAX, 0.0, NORMALIZED_MAX))
    norm_y = round(_clamp((phys_y / orig_h) * NORMALIZED_MAX, 0.0, NORMALIZED_MAX))
    return norm_x, norm_y
