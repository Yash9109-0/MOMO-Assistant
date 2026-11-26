"""Offscreen Qt UI smoke tests for ChatWindow and AgentWorker."""

from __future__ import annotations

import os
from unittest.mock import MagicMock

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QLabel

from screenpilot.config import Settings
from screenpilot.core.agent import AgentCallbacks
from screenpilot.ui.chat_window import ChatWindow
from screenpilot.ui.wizard import FirstRunWizard


class FakeAgent:
    """Fake async agent emitting a step and final message."""

    def __init__(self, callbacks: AgentCallbacks) -> None:
        self.callbacks = callbacks
        self.stopped = False

    def request_stop(self) -> None:
        self.stopped = True

    def pause(self) -> None:
        pass

    def resume(self) -> None:
        pass

    async def run(self, goal: str) -> str:
        if self.callbacks.on_step:
            self.callbacks.on_step(f"Planning goal: {goal}")
        reply = f"Completed: {goal}"
        if self.callbacks.on_agent_message:
            self.callbacks.on_agent_message(reply)
        return reply


def test_chat_window_offscreen_smoke(monkeypatch: object) -> None:
    """ChatWindow opens offscreen, sends a message to FakeAgent, and renders bubbles."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _ = monkeypatch
    app = QApplication.instance() or QApplication([])

    settings = Settings()
    settings.ui.first_run_completed = True
    fake_voice = MagicMock()
    fake_voice.mode = "push_to_talk"

    window = ChatWindow(
        settings,
        agent_factory=lambda cb: FakeAgent(cb),
        voice_service=fake_voice,
        enable_tray=False,
        prompt_first_run=False,
    )
    window.show()
    window.send_user_text("Open calculator")

    # Pump Qt events briefly until FakeAgent finishes on worker thread
    for _ in range(25):
        app.processEvents()
        if not window._running:
            break
        QTimer.singleShot(20, app.quit)
        app.exec()

    labels = [lbl.text() for lbl in window._chat_list.findChildren(QLabel)]
    assert any("Open calculator" in txt for txt in labels)
    assert any("Planning goal: Open calculator" in txt for txt in labels)
    assert any("Completed: Open calculator" in txt for txt in labels)

    window.close()


def test_first_run_wizard_offscreen_smoke() -> None:
    """FirstRunWizard constructs all 7 pages cleanly offscreen."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _ = QApplication.instance() or QApplication([])
    wizard = FirstRunWizard(Settings())
    assert len(wizard.pageIds()) == 7
    assert wizard.demo_goal == "open the calculator and compute 12 times 12"
    wizard.close()


def test_chat_window_worker_error_renders_on_ui_thread() -> None:
    """Worker exceptions render an Error bubble on the UI thread without thread errors."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])

    class FailingAgent:
        def request_stop(self) -> None:
            pass

        def pause(self) -> None:
            pass

        def resume(self) -> None:
            pass

        async def run(self, _goal: str) -> str:
            raise RuntimeError("Simulated 404 model failure")

    settings = Settings()
    settings.ui.first_run_completed = True
    fake_voice = MagicMock()
    fake_voice.mode = "push_to_talk"

    window = ChatWindow(
        settings,
        agent_factory=lambda _cb: FailingAgent(),
        voice_service=fake_voice,
        enable_tray=False,
        prompt_first_run=False,
    )
    window.show()
    window.send_user_text("Trigger failure")

    for _ in range(25):
        app.processEvents()
        if not window._running:
            break
        QTimer.singleShot(20, app.quit)
        app.exec()

    labels = [lbl.text() for lbl in window._chat_list.findChildren(QLabel)]
    assert any("Error: Simulated 404 model failure" in txt for txt in labels)
    window.close()


def test_chat_window_transcribing_status_resets() -> None:
    """Status strip resets from Transcribing back to Listening/Idle when done."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    _ = QApplication.instance() or QApplication([])

    settings = Settings()
    settings.ui.first_run_completed = True
    fake_voice = MagicMock()
    fake_voice.mode = "continuous"
    fake_voice.is_listening = True

    window = ChatWindow(
        settings,
        voice_service=fake_voice,
        enable_tray=False,
        prompt_first_run=False,
    )
    window._on_transcribing_changed(True)
    assert "Transcribing" in window._status_strip.text()
    window._on_transcribing_changed(False)
    assert "Listening" in window._status_strip.text()
    window.close()
