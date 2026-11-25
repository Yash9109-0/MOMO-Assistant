"""Unit tests for normalized <-> OS screen coordinate conversion."""

from __future__ import annotations

import pytest
from PIL import Image

from screenpilot.screen.capture import CapturedFrame
from screenpilot.screen.coords import normalized_to_screen, screen_to_normalized
from screenpilot.screen.overlay import draw_grid, draw_marker, zoom_refine


def _make_frame(
    original_size: tuple[int, int],
    scaled_size: tuple[int, int],
    monitor_offset: tuple[int, int] = (0, 0),
    scale_factor: float = 1.0,
) -> CapturedFrame:
    """Create a synthetic CapturedFrame for testing."""
    return CapturedFrame(
        image=Image.new("RGB", scaled_size, color=(20, 20, 20)),
        original_size=original_size,
        scaled_size=scaled_size,
        monitor_offset=monitor_offset,
        scale_factor=scale_factor,
        timestamp=0.0,
    )


@pytest.mark.parametrize(
    ("frame", "norm_pt", "expected_screen"),
    [
        # Standard 1080p downscaled to 1280x720, primary monitor
        (_make_frame((1920, 1080), (1280, 720), (0, 0), 1.0), (0, 0), (0, 0)),
        (_make_frame((1920, 1080), (1280, 720), (0, 0), 1.0), (500, 500), (960, 540)),
        (_make_frame((1920, 1080), (1280, 720), (0, 0), 1.0), (1000, 1000), (1920, 1080)),
        # Secondary monitor to the right (offset +1920, 0)
        (_make_frame((1920, 1080), (1280, 720), (1920, 0), 1.0), (500, 500), (2880, 540)),
        # Secondary monitor to the left with negative offset (-1280, 100)
        (_make_frame((1280, 800), (1280, 800), (-1280, 100), 1.0), (500, 500), (-640, 500)),
        # macOS Retina 2x: 2880x1800 physical, 1440x900 logical
        (_make_frame((2880, 1800), (1280, 800), (0, 0), 2.0), (500, 500), (720, 450)),
        # Windows 150% DPI-unaware scaling: 1920x1080 physical -> 1280x720 logical
        (_make_frame((1920, 1080), (1280, 720), (100, 50), 1.5), (500, 500), (740, 410)),
    ],
)
def test_normalized_to_screen(
    frame: CapturedFrame,
    norm_pt: tuple[int, int],
    expected_screen: tuple[int, int],
) -> None:
    """normalized_to_screen handles downscaling, offsets, and DPI/Retina scaling."""
    assert normalized_to_screen(norm_pt[0], norm_pt[1], frame) == expected_screen


@pytest.mark.parametrize(
    "frame",
    [
        _make_frame((1920, 1080), (1280, 720), (0, 0), 1.0),
        _make_frame((1920, 1080), (1280, 720), (1920, 0), 1.0),
        _make_frame((1280, 720), (1280, 720), (-1280, -200), 1.0),
        _make_frame((2880, 1800), (1280, 800), (0, 0), 2.0),
        _make_frame((1920, 1080), (1280, 720), (200, 100), 1.5),
    ],
)
def test_round_trip_accuracy_within_one_pixel(frame: CapturedFrame) -> None:
    """screen -> normalized -> screen round-trip stays within 1 pixel."""
    logical_w = round(frame.original_size[0] / frame.scale_factor)
    logical_h = round(frame.original_size[1] / frame.scale_factor)
    ox, oy = frame.monitor_offset

    sample_points = [
        (ox, oy),
        (ox + logical_w // 4, oy + logical_h // 4),
        (ox + logical_w // 2, oy + logical_h // 2),
        (ox + (3 * logical_w) // 4, oy + (3 * logical_h) // 4),
        (ox + logical_w - 1, oy + logical_h - 1),
    ]

    for sx, sy in sample_points:
        nx, ny = screen_to_normalized(sx, sy, frame)
        rx, ry = normalized_to_screen(nx, ny, frame)
        assert abs(rx - sx) <= 1
        assert abs(ry - sy) <= 1


def test_overlay_and_zoom_refine() -> None:
    """draw_grid, draw_marker, and zoom_refine preserve types and map coordinates."""
    frame = _make_frame((2000, 1000), (1000, 500), (100, 200), 1.0)
    gridded = draw_grid(frame.image)
    marked = draw_marker(frame.image, 500, 250)

    assert gridded.size == frame.scaled_size
    assert marked.size == frame.scaled_size

    zoomed = zoom_refine(frame, "C4", padding_cells=0.0)
    # Cell C4 (col=2, row=3) in 2000x1000 -> x in [400, 600], y in [300, 400]
    # Center of zoomed frame (500, 500) -> screen (100 + 500, 200 + 350) = (600, 550)
    assert normalized_to_screen(500, 500, zoomed) == (600, 550)
