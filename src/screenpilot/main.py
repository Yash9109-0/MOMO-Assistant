"""Application entry point for ScreenPilot."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from loguru import logger
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from screenpilot.config import load_settings
from screenpilot.ui.chat_window import ChatWindow


def _configure_logging(save_logs: bool) -> None:
    """Configure rotating loguru file output when local logging is enabled."""
    if not save_logs:
        return
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        log_dir / "screenpilot.log",
        rotation="5 MB",
        retention=3,
        level="INFO",
        enqueue=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ScreenPilot desktop application.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="screenpilot", description="ScreenPilot desktop agent")
    parser.add_argument(
        "--headless-check",
        action="store_true",
        help="Initialize config and Qt window, then exit immediately.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    settings = load_settings()
    _configure_logging(settings.agent.save_run_logs)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    window = ChatWindow(
        settings,
        enable_tray=not args.headless_check,
        prompt_first_run=not args.headless_check,
    )
    window.show()

    if args.headless_check:
        QTimer.singleShot(0, app.quit)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
