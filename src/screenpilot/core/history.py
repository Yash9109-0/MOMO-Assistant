"""Conversation and action history management with optional per-run disk logs."""

from __future__ import annotations

import datetime
import json
import shutil
from pathlib import Path
from typing import Any

from screenpilot.screen.capture import CapturedFrame


def delete_all_logs(runs_dir: str | Path = "runs", logs_dir: str | Path = "logs") -> int:
    """Delete all local run folders and log files. Returns count of removed items."""
    removed = 0
    for target in (Path(runs_dir), Path(logs_dir)):
        if target.is_dir():
            for child in target.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed += 1
    return removed


class RunHistory:
    """Maintains text step summaries and optional per-run screenshot/JSON artifacts."""

    def __init__(self, save_run_logs: bool = True, base_dir: str | Path = "runs") -> None:
        self.steps: list[str] = []
        self.save_run_logs = save_run_logs
        self.run_dir: Path | None = None
        if save_run_logs:
            stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            self.run_dir = Path(base_dir) / f"run_{stamp}"
            self.run_dir.mkdir(parents=True, exist_ok=True)

    def add_step(
        self,
        step_index: int,
        summary: str,
        *,
        frame: CapturedFrame | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Record a step summary and optionally persist screenshot + JSON metadata."""
        self.steps.append(summary)
        if not self.save_run_logs or self.run_dir is None:
            return

        if frame is not None:
            img_path = self.run_dir / f"step_{step_index:03d}.jpg"
            frame.image.convert("RGB").save(img_path, format="JPEG", quality=80)

        if payload is not None:
            json_path = self.run_dir / f"step_{step_index:03d}.json"
            json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
