"""System tray icon and quick-action menu for ScreenPilot."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon, QWidget


def _create_default_icon() -> QIcon:
    """Render a crisp programmatic tray icon."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#3B6CE6"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(4, 4, 56, 56, 14, 14)
    painter.setPen(QColor("#FFFFFF"))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "SP")
    painter.end()
    return QIcon(pixmap)


class TrayIcon(QSystemTrayIcon):
    """System tray icon exposing Show/Hide, Pause/Resume, Stop, Settings, and Quit."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        on_toggle_window: Callable[[], None] | None = None,
        on_toggle_pause: Callable[[], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        on_settings: Callable[[], None] | None = None,
        on_quit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(_create_default_icon(), parent)
        self.setToolTip("ScreenPilot")

        self._menu = QMenu(parent)
        self.act_show = QAction("Show / Hide", self._menu)
        self.act_pause = QAction("Pause / Resume", self._menu)
        self.act_stop = QAction("Stop", self._menu)
        self.act_settings = QAction("Settings", self._menu)
        self.act_quit = QAction("Quit", self._menu)

        if on_toggle_window:
            self.act_show.triggered.connect(on_toggle_window)
        if on_toggle_pause:
            self.act_pause.triggered.connect(on_toggle_pause)
        if on_stop:
            self.act_stop.triggered.connect(on_stop)
        if on_settings:
            self.act_settings.triggered.connect(on_settings)
        if on_quit:
            self.act_quit.triggered.connect(on_quit)

        self._menu.addAction(self.act_show)
        self._menu.addAction(self.act_pause)
        self._menu.addAction(self.act_stop)
        self._menu.addSeparator()
        self._menu.addAction(self.act_settings)
        self._menu.addSeparator()
        self._menu.addAction(self.act_quit)
        self.setContextMenu(self._menu)
