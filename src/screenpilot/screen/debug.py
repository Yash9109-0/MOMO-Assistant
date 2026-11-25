"""CLI debug utility for screen capture, grid overlay, and marker verification.

Run with: `python -m screenpilot.screen.debug`
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from mss.exception import ScreenShotError
from PIL import Image, ImageDraw

from screenpilot.screen.capture import CapturedFrame, capture_screen
from screenpilot.screen.coords import normalized_to_screen, screen_to_normalized
from screenpilot.screen.overlay import draw_grid, draw_marker


def _make_synthetic_frame(width: int = 1280, height: int = 720) -> CapturedFrame:
    """Create a synthetic gradient test frame for headless environments."""
    image = Image.new("RGB", (width, height), color=(30, 40, 55))
    draw = ImageDraw.Draw(image)
    draw.rectangle([80, 80, width - 80, height - 80], outline=(100, 180, 255), width=3)
    return CapturedFrame(
        image=image,
        original_size=(width, height),
        scaled_size=(width, height),
        monitor_offset=(0, 0),
        scale_factor=1.0,
        timestamp=time.time(),
    )


def main(argv: list[str] | None = None) -> int:
    """Capture the active monitor and save debug artifacts to `./debug/`."""
    parser = argparse.ArgumentParser(
        prog="python -m screenpilot.screen.debug",
        description="Save screenshot, gridded overlay, and marker test images to ./debug/.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use a synthetic frame instead of live screen capture (for headless testing).",
    )
    args = parser.parse_args(argv)

    out_dir = Path("debug")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        frame = _make_synthetic_frame()
    else:
        try:
            frame = capture_screen()
        except (ScreenShotError, PermissionError) as exc:
            print(
                f"Screen capture failed ({exc}). "
                "Ensure an unlocked interactive display session is active, "
                "or run with --synthetic for headless verification.",
                file=sys.stderr,
            )
            return 1

    screenshot_path = out_dir / "screenshot.png"
    grid_path = out_dir / "gridded.png"
    marker_path = out_dir / "marker.png"

    frame.image.save(screenshot_path)
    draw_grid(frame.image).save(grid_path)

    center_x = frame.scaled_size[0] // 2
    center_y = frame.scaled_size[1] // 2
    draw_marker(frame.image, center_x, center_y).save(marker_path)

    sx, sy = normalized_to_screen(500, 500, frame)
    nx, ny = screen_to_normalized(sx, sy, frame)

    print(f"Captured original_size={frame.original_size}, scaled_size={frame.scaled_size}")
    print(f"monitor_offset={frame.monitor_offset}, scale_factor={frame.scale_factor}")
    print(f"Center normalized(500, 500) -> screen({sx}, {sy}) -> normalized({nx}, {ny})")
    print(f"Saved: {screenshot_path}, {grid_path}, {marker_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
