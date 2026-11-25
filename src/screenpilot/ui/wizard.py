"""Multi-step First-Run Wizard for ScreenPilot onboarding."""

from __future__ import annotations

from typing import Any

import numpy as np
import sounddevice as sd
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QWizard,
    QWizardPage,
)

from screenpilot.config import Settings, save_api_key, save_settings
from screenpilot.voice.recorder import list_input_devices
from screenpilot.voice.stt import SpeechToText


class _WelcomePage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("Welcome to ScreenPilot")
        layout = QVBoxLayout(self)
        lbl = QLabel(
            "ScreenPilot is a local-first desktop assistant that observes your screen "
            "and helps complete tasks using mouse, keyboard, text, and voice."
        )
        lbl.setWordWrap(True)
        layout.addWidget(lbl)


class _PrivacyPage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("Privacy Notice")
        layout = QVBoxLayout(self)
        notice = QLabel(
            "Screenshots of your screen are sent to OpenRouter and the provider of the "
            "selected free model. Free models may log or train on prompts.\n\n"
            "Do not use ScreenPilot while sensitive information (banking, passwords, "
            "private documents) is visible."
        )
        notice.setWordWrap(True)
        layout.addWidget(notice)


class _ApiKeyPage(QWizardPage):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.setTitle("OpenRouter API Key")
        layout = QVBoxLayout(self)
        link = QLabel(
            'Create a free OpenRouter key at: <a href="https://openrouter.ai/keys">'
            "https://openrouter.ai/keys</a>"
        )
        link.setOpenExternalLinks(True)
        link.setWordWrap(True)
        layout.addWidget(link)

        self.key_edit = QLineEdit(settings.openrouter.api_key)
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("sk-or-v1-...")
        layout.addWidget(self.key_edit)


class _InputModePage(QWizardPage):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.setTitle("Choose Input Mode")
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select how you want to interact with ScreenPilot:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["both", "text", "voice"])
        self.mode_combo.setCurrentText(settings.input.mode)
        layout.addWidget(self.mode_combo)


class _MicTestPage(QWizardPage):
    def __init__(self) -> None:
        super().__init__()
        self.setTitle("Microphone Test")
        layout = QVBoxLayout(self)
        self.status_lbl = QLabel("Click 'Test Microphone' to check input levels.")
        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 100)
        self.test_btn = QPushButton("Test Microphone")
        self.test_btn.clicked.connect(self._toggle_test)
        layout.addWidget(self.status_lbl)
        layout.addWidget(self.level_bar)
        layout.addWidget(self.test_btn)

        self._stream: sd.InputStream | None = None
        self._level = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(lambda: self.level_bar.setValue(int(self._level)))

    def _toggle_test(self) -> None:
        if self._stream is not None:
            self.cleanupPage()
            return
        try:
            devices = list_input_devices()
            if not devices:
                self.status_lbl.setText("No microphone found. You can still use Text mode.")
                return
            dev_idx = devices[0].index

            def _cb(indata: np.ndarray, _f: int, _t: Any, _s: Any) -> None:
                rms = float(np.sqrt(np.mean(np.square(indata))))
                self._level = min(100.0, rms * 400.0)

            self._stream = sd.InputStream(
                samplerate=16000, channels=1, dtype="float32", device=dev_idx, callback=_cb
            )
            self._stream.start()
            self._timer.start()
            self.test_btn.setText("Stop Test")
            self.status_lbl.setText(f"Listening on: {devices[0].name}")
        except Exception as exc:
            self.status_lbl.setText(f"Microphone unavailable: {exc}")

    def cleanupPage(self) -> None:
        self._timer.stop()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.test_btn.setText("Test Microphone")
        self.level_bar.setValue(0)


class _WhisperDownloadPage(QWizardPage):
    status_signal = Signal(str)

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.setTitle("Local Voice Model (faster-whisper)")
        self._settings = settings
        layout = QVBoxLayout(self)
        self.info_lbl = QLabel(
            f"Model '{settings.voice.whisper_model}' runs locally on CPU (free & offline)."
        )
        self.info_lbl.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.dl_btn = QPushButton("Download / Verify Model")
        self.dl_btn.clicked.connect(self._start_download)
        layout.addWidget(self.info_lbl)
        layout.addWidget(self.progress)
        layout.addWidget(self.dl_btn)
        self.status_signal.connect(self._on_status)

    def _start_download(self) -> None:
        self.dl_btn.setEnabled(False)
        self.progress.setRange(0, 0)
        self.info_lbl.setText("Downloading / loading model in background...")
        stt = SpeechToText(self._settings.voice, on_status=self.status_signal.emit)
        stt.preload_async()

    def _on_status(self, status: str) -> None:
        self.progress.setRange(0, 100)
        if status == "ready":
            self.progress.setValue(100)
            self.info_lbl.setText("Whisper model is ready!")
        elif status.startswith("error:"):
            self.progress.setValue(0)
            self.info_lbl.setText(status)
            self.dl_btn.setEnabled(True)


class _DemoTaskPage(QWizardPage):
    DEMO_GOAL = "open the calculator and compute 12 times 12"

    def __init__(self) -> None:
        super().__init__()
        self.setTitle("Ready to Try a Safe Demo")
        self.run_demo = False
        layout = QVBoxLayout(self)
        lbl = QLabel(
            f'You are all set! Click "Run Demo Task" or Finish to start.\n\n'
            f'Demo task: "{self.DEMO_GOAL}"'
        )
        lbl.setWordWrap(True)
        btn = QPushButton("Run Demo Task on Finish")
        btn.setCheckable(True)
        btn.toggled.connect(self._set_demo)
        layout.addWidget(lbl)
        layout.addWidget(btn)

    def _set_demo(self, checked: bool) -> None:
        self.run_demo = checked


class FirstRunWizard(QWizard):
    """7-step onboarding wizard for first-time ScreenPilot users."""

    def __init__(self, settings: Settings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ScreenPilot Setup Wizard")
        self.resize(480, 360)
        self._settings = settings

        self._welcome = _WelcomePage()
        self._privacy = _PrivacyPage()
        self._api_key = _ApiKeyPage(settings)
        self._input_mode = _InputModePage(settings)
        self._mic_test = _MicTestPage()
        self._whisper = _WhisperDownloadPage(settings)
        self._demo = _DemoTaskPage()

        for page in (
            self._welcome,
            self._privacy,
            self._api_key,
            self._input_mode,
            self._mic_test,
            self._whisper,
            self._demo,
        ):
            self.addPage(page)

    @property
    def should_run_demo(self) -> bool:
        """Whether the user opted to run the safe calculator demo on finish."""
        return self._demo.run_demo

    @property
    def demo_goal(self) -> str:
        """The safe demo task prompt."""
        return self._demo.DEMO_GOAL

    def accept(self) -> None:
        self._mic_test.cleanupPage()
        key = self._api_key.key_edit.text().strip()
        if key:
            self._settings.openrouter.api_key = key
            save_api_key(key)
        self._settings.input.mode = self._input_mode.mode_combo.currentText()  # type: ignore[assignment]
        self._settings.ui.first_run_completed = True
        save_settings(self._settings)
        super().accept()
