"""Visual overlays (coordinate grid, click markers, and zoom-refine crops)."""

from __future__ import annotations

import string
import time
from collections.abc import Sequence

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from screenpilot.screen.capture import CapturedFrame


def _col_label(index: int) -> str:
    """Convert 0-based column index to letter label (A, B, ..., Z, AA, ...)."""
    if index < len(string.ascii_uppercase):
        return string.ascii_uppercase[index]
    return f"C{index + 1}"


def parse_cell_label(cell: str, rows: int = 10, cols: int = 10) -> tuple[int, int]:
    """Parse a grid cell label like `'C4'` into `(col_index, row_index)` (0-based)."""
    cleaned = cell.strip().upper()
    if len(cleaned) < 2 or not cleaned[0].isalpha() or not cleaned[1:].isdigit():
        raise ValueError(f"Invalid grid cell label: {cell!r}")

    col_idx = ord(cleaned[0]) - ord("A")
    row_idx = int(cleaned[1:]) - 1
    if not (0 <= col_idx < cols) or not (0 <= row_idx < rows):
        raise ValueError(f"Cell {cell!r} out of bounds for {cols}x{rows} grid.")
    return col_idx, row_idx


def draw_grid(image: Image.Image, rows: int = 10, cols: int = 10) -> Image.Image:
    """Draw a light, semi-transparent labeled grid (A-J, 1-10) on a copy of `image`."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    width, height = base.size
    cell_w = width / cols
    cell_h = height / rows

    line_color = (255, 255, 255, 95)
    shadow_color = (0, 0, 0, 120)
    text_color = (255, 255, 0, 210)

    for c in range(1, cols):
        x = round(c * cell_w)
        draw.line([(x, 0), (x, height)], fill=line_color, width=1)

    for r in range(1, rows):
        y = round(r * cell_h)
        draw.line([(0, y), (width, y)], fill=line_color, width=1)

    for r in range(rows):
        for c in range(cols):
            label = f"{_col_label(c)}{r + 1}"
            tx = round(c * cell_w + 4)
            ty = round(r * cell_h + 4)
            draw.rectangle([tx - 2, ty - 1, tx + 22, ty + 13], fill=shadow_color)
            draw.text((tx, ty), label, fill=text_color, font=font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def draw_marker(image: Image.Image, x: int, y: int, radius: int = 14) -> Image.Image:
    """Draw a red crosshair marker at `(x, y)` on a copy of `image`."""
    marked = image.copy().convert("RGB")
    draw = ImageDraw.Draw(marked)
    red = (235, 45, 45)
    white = (255, 255, 255)

    draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=white, width=4)
    draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=red, width=2)
    arm = radius + 6
    draw.line([(x - arm, y), (x + arm, y)], fill=red, width=2)
    draw.line([(x, y - arm), (x, y + arm)], fill=red, width=2)
    draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=red)
    return marked


def blur_regions(
    image: Image.Image,
    regions: Sequence[Sequence[int]],
    radius: int = 18,
) -> Image.Image:
    """Blur normalized `[x1, y1, x2, y2]` (`0..1000`) regions on a copy of `image`."""
    if not regions:
        return image
    out = image.copy().convert("RGB")
    w, h = out.size
    for region in regions:
        if len(region) != 4:
            continue
        x1 = max(0, min(w, round((region[0] / 1000.0) * w)))
        y1 = max(0, min(h, round((region[1] / 1000.0) * h)))
        x2 = max(0, min(w, round((region[2] / 1000.0) * w)))
        y2 = max(0, min(h, round((region[3] / 1000.0) * h)))
        if x2 <= x1 or y2 <= y1:
            continue
        crop = out.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=radius))
        out.paste(crop, (x1, y1))
    return out


def zoom_refine(
    frame: CapturedFrame,
    cell: str,
    rows: int = 10,
    cols: int = 10,
    padding_cells: float = 0.25,
) -> CapturedFrame:
    """Crop around a chosen grid cell, upscale it, and return a new `CapturedFrame`.

    Normalized coordinates `(0..1000)` on the returned frame map directly back
    to the exact OS screen coordinates inside the cropped region.
    """
    col_idx, row_idx = parse_cell_label(cell, rows=rows, cols=cols)
    scaled_w, scaled_h = frame.scaled_size
    orig_w, orig_h = frame.original_size

    cell_w = scaled_w / cols
    cell_h = scaled_h / rows

    x0_s = max(0, round((col_idx - padding_cells) * cell_w))
    y0_s = max(0, round((row_idx - padding_cells) * cell_h))
    x1_s = min(scaled_w, round((col_idx + 1 + padding_cells) * cell_w))
    y1_s = min(scaled_h, round((row_idx + 1 + padding_cells) * cell_h))

    crop_img = frame.image.crop((x0_s, y0_s, x1_s, y1_s))
    upscaled = crop_img.resize(frame.scaled_size, Image.Resampling.LANCZOS)

    ratio_x = orig_w / scaled_w
    ratio_y = orig_h / scaled_h
    x0_p = round(x0_s * ratio_x)
    y0_p = round(y0_s * ratio_y)
    x1_p = round(x1_s * ratio_x)
    y1_p = round(y1_s * ratio_y)

    crop_orig_size = (max(1, x1_p - x0_p), max(1, y1_p - y0_p))
    offset_x, offset_y = frame.monitor_offset
    new_offset = (
        round(offset_x + x0_p / frame.scale_factor),
        round(offset_y + y0_p / frame.scale_factor),
    )

    return CapturedFrame(
        image=upscaled,
        original_size=crop_orig_size,
        scaled_size=upscaled.size,
        monitor_offset=new_offset,
        scale_factor=frame.scale_factor,
        timestamp=time.time(),
    )
