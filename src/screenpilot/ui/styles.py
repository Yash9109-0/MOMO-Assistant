"""Theme constants and QSS stylesheets for ScreenPilot's floating UI."""

from __future__ import annotations

from typing import Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

ThemeMode = Literal["system", "dark", "light"]


def resolve_theme(theme: ThemeMode) -> Literal["dark", "light"]:
    """Resolve `'system'` to `'dark'` or `'light'` based on OS color scheme."""
    if theme in ("dark", "light"):
        return theme
    app = QApplication.instance()
    if app is not None:
        scheme = app.styleHints().colorScheme()
        if scheme == Qt.ColorScheme.Dark:
            return "dark"
    return "dark"


def build_stylesheet(theme: ThemeMode = "system") -> str:
    """Return modern QSS stylesheet for dark or light mode."""
    resolved = resolve_theme(theme)
    if resolved == "dark":
        bg = "#16181D"
        surface = "#20242C"
        border = "#2E3440"
        text = "#ECEFF4"
        muted = "#9AA4B2"
        accent = "#5E81AC"
        accent_hover = "#6F94C2"
        user_bubble = "#3B5998"
        agent_bubble = "#252A34"
        input_bg = "#1B1F27"
    else:
        bg = "#F7F8FA"
        surface = "#FFFFFF"
        border = "#DCE1E8"
        text = "#1E242B"
        muted = "#637083"
        accent = "#3B6CE6"
        accent_hover = "#2E5BD0"
        user_bubble = "#3B6CE6"
        agent_bubble = "#EAEEF4"
        input_bg = "#FFFFFF"

    return f"""
    QWidget#RootContainer {{
        background-color: {bg};
        border: 1px solid {border};
        border-radius: 14px;
        color: {text};
        font-family: "Segoe UI", "Inter", sans-serif;
        font-size: 13px;
    }}
    QWidget#HeaderBar {{
        background-color: {surface};
        border-top-left-radius: 14px;
        border-top-right-radius: 14px;
        border-bottom: 1px solid {border};
    }}
    QLabel#TitleLabel {{
        font-weight: 600;
        font-size: 14px;
        color: {text};
    }}
    QLabel#StatusStrip {{
        color: {muted};
        font-size: 11px;
    }}
    QScrollArea#ChatScroll {{
        background-color: transparent;
        border: none;
    }}
    QWidget#ChatList {{
        background-color: transparent;
    }}
    QLabel#UserBubble {{
        background-color: {user_bubble};
        color: #FFFFFF;
        border-radius: 12px;
        padding: 8px 12px;
    }}
    QLabel#AgentBubble {{
        background-color: {agent_bubble};
        color: {text};
        border-radius: 12px;
        padding: 8px 12px;
    }}
    QLabel#StepLine {{
        color: {muted};
        font-size: 11px;
        padding: 2px 6px;
    }}
    QFrame#NeedUserBox {{
        background-color: {surface};
        border: 1px solid {accent};
        border-radius: 10px;
        padding: 8px;
    }}
    QPlainTextEdit#PromptInput {{
        background-color: {input_bg};
        color: {text};
        border: 1px solid {border};
        border-radius: 10px;
        padding: 6px 8px;
    }}
    QPushButton {{
        background-color: {surface};
        color: {text};
        border: 1px solid {border};
        border-radius: 8px;
        padding: 6px 10px;
    }}
    QPushButton:hover {{
        border-color: {accent};
    }}
    QPushButton#SendButton {{
        background-color: {accent};
        color: #FFFFFF;
        border: none;
        font-weight: 600;
    }}
    QPushButton#SendButton:hover {{
        background-color: {accent_hover};
    }}
    QPushButton#MicButton[listening="true"] {{
        background-color: #D94848;
        color: #FFFFFF;
        border: none;
    }}
    QPushButton#StopButton {{
        background-color: #D9383A;
        color: #FFFFFF;
        border: none;
        font-weight: 700;
        padding: 8px 14px;
    }}
    QPushButton#StopButton:hover {{
        background-color: #B92B2D;
    }}
    """
