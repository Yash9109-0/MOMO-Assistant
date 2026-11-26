"""Tabbed Settings dialog for ScreenPilot (General, AI, Voice, Safety, Hotkeys)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from screenpilot.config import OpenRouterSettings, Settings, save_api_key, save_settings
from screenpilot.core.history import delete_all_logs
from screenpilot.llm.model_router import fetch_free_vision_models
from screenpilot.llm.openrouter_client import OpenRouterClient
from screenpilot.llm.providers import OLLAMA_SETUP_HINT, OllamaProvider
from screenpilot.voice.recorder import list_input_devices


class SettingsDialog(QDialog):
    """Multi-tab settings editor persisting to `settings.yaml` and OS keyring/`.env`."""

    def __init__(
        self,
        settings: Settings,
        parent: QWidget | None = None,
        settings_path: str | Path = "settings.yaml",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ScreenPilot Settings")
        self.resize(520, 460)
        self._settings = settings.model_copy(deep=True)
        self._settings_path = settings_path
        self._mic_stream: sd.InputStream | None = None
        self._mic_level = 0.0

        root = QVBoxLayout(self)
        self.tabs = QTabWidget(self)
        root.addWidget(self.tabs)

        self._build_general_tab()
        self._build_ai_tab()
        self._build_voice_tab()
        self._build_safety_tab()
        self._build_hotkeys_tab()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._level_timer = QTimer(self)
        self._level_timer.setInterval(80)
        self._level_timer.timeout.connect(self._update_level_bar)
        self.tabs.currentChanged.connect(self._on_tab_changed)

    def _build_general_tab(self) -> None:
        tab = QWidget()
        form = QFormLayout(tab)

        self.input_mode_combo = QComboBox()
        self.input_mode_combo.addItems(["both", "text", "voice"])
        self.input_mode_combo.setCurrentText(self._settings.input.mode)

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["system", "dark", "light"])
        self.theme_combo.setCurrentText(self._settings.ui.theme)

        self.always_on_top_chk = QCheckBox("Keep window always on top")
        self.always_on_top_chk.setChecked(self._settings.ui.always_on_top)

        self.start_with_os_chk = QCheckBox("Start ScreenPilot with OS")
        self.start_with_os_chk.setChecked(self._settings.ui.start_with_os)

        form.addRow("Input mode:", self.input_mode_combo)
        form.addRow("Theme:", self.theme_combo)
        form.addRow("", self.always_on_top_chk)
        form.addRow("", self.start_with_os_chk)
        self.tabs.addTab(tab, "General")

    def _build_ai_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        form = QFormLayout()

        key_row = QHBoxLayout()
        self.api_key_edit = QLineEdit(self._settings.openrouter.api_key)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.show_key_btn = QPushButton("Show")
        self.show_key_btn.setCheckable(True)
        self.show_key_btn.toggled.connect(self._toggle_api_key_visibility)
        self.test_key_btn = QPushButton("Test")
        self.test_key_btn.clicked.connect(self._on_test_api_key)
        key_row.addWidget(self.api_key_edit)
        key_row.addWidget(self.show_key_btn)
        key_row.addWidget(self.test_key_btn)
        form.addRow("OpenRouter API Key:", key_row)

        ollama_row = QHBoxLayout()
        self.ollama_url_edit = QLineEdit(self._settings.ollama.base_url)
        test_ollama_btn = QPushButton("Test Ollama")
        test_ollama_btn.clicked.connect(self._on_test_ollama)
        bench_ollama_btn = QPushButton("Benchmark local model")
        bench_ollama_btn.clicked.connect(self._on_benchmark_ollama)
        ollama_row.addWidget(self.ollama_url_edit)
        ollama_row.addWidget(test_ollama_btn)
        ollama_row.addWidget(bench_ollama_btn)
        form.addRow("Ollama URL:", ollama_row)

        self.max_steps_spin = QSpinBox()
        self.max_steps_spin.setRange(1, 200)
        self.max_steps_spin.setValue(self._settings.agent.max_steps)

        self.step_delay_spin = QDoubleSpinBox()
        self.step_delay_spin.setRange(0.0, 10.0)
        self.step_delay_spin.setSingleStep(0.25)
        self.step_delay_spin.setValue(self._settings.agent.step_delay_s)

        form.addRow("Max steps:", self.max_steps_spin)
        form.addRow("Step delay (s):", self.step_delay_spin)
        layout.addLayout(form)

        layout.addWidget(QLabel("Free Vision Models (drag to reorder):"))
        self.models_list = QListWidget()
        self.models_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.models_list.addItems(self._settings.openrouter.models)
        layout.addWidget(self.models_list)

        add_row = QHBoxLayout()
        self.new_model_edit = QLineEdit()
        self.new_model_edit.setPlaceholderText("provider/model-id:free")
        add_btn = QPushButton("Add")
        add_btn.clicked.connect(self._on_add_model)
        rem_btn = QPushButton("Remove")
        rem_btn.clicked.connect(self._on_remove_model)
        up_btn = QPushButton("Up")
        up_btn.clicked.connect(lambda: self._move_model(-1))
        down_btn = QPushButton("Down")
        down_btn.clicked.connect(lambda: self._move_model(1))
        fetch_btn = QPushButton("Fetch free vision models")
        fetch_btn.clicked.connect(self._on_fetch_models)
        for btn in (self.new_model_edit, add_btn, rem_btn, up_btn, down_btn):
            add_row.addWidget(btn)
        layout.addLayout(add_row)
        layout.addWidget(fetch_btn)
        self.tabs.addTab(tab, "AI")

    def _build_voice_tab(self) -> None:
        tab = QWidget()
        form = QFormLayout(tab)

        self.mic_combo = QComboBox()
        self._populate_mics()

        self.mic_level_bar = QProgressBar()
        self.mic_level_bar.setRange(0, 100)
        self.mic_level_bar.setTextVisible(False)

        self.whisper_combo = QComboBox()
        self.whisper_combo.addItems(
            [
                "tiny.en",
                "base.en",
                "small.en",
                "medium.en",
                "tiny",
                "base",
                "small",
                "medium",
                "large-v3",
            ]
        )
        self.whisper_combo.setCurrentText(self._settings.voice.whisper_model)

        self.language_edit = QLineEdit(self._settings.voice.language)
        self.ptt_edit = QLineEdit(self._settings.voice.push_to_talk_hotkey)
        self.continuous_chk = QCheckBox("Continuous listening (requires wake word)")
        self.continuous_chk.setChecked(self._settings.voice.continuous_listening)
        self.wake_word_edit = QLineEdit(self._settings.voice.wake_word or "")
        self.wake_word_edit.setPlaceholderText("e.g. hey pilot")
        self.tts_chk = QCheckBox("Enable offline TTS responses")
        self.tts_chk.setChecked(self._settings.voice.tts_enabled)

        form.addRow("Microphone:", self.mic_combo)
        form.addRow("Input level:", self.mic_level_bar)
        form.addRow("Whisper model:", self.whisper_combo)
        form.addRow("Language ('en' or 'auto'):", self.language_edit)
        form.addRow("Push-to-talk hotkey:", self.ptt_edit)
        form.addRow("", self.continuous_chk)
        form.addRow("Wake word:", self.wake_word_edit)
        form.addRow("", self.tts_chk)
        self.tabs.addTab(tab, "Voice")

    def _build_safety_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.confirm_dangerous_chk = QCheckBox("Confirm dangerous actions before executing")
        self.confirm_dangerous_chk.setChecked(self._settings.agent.confirm_dangerous)
        self.confirm_before_task_chk = QCheckBox("Ask permission before starting any task")
        self.confirm_before_task_chk.setChecked(self._settings.agent.confirm_before_task)
        self.save_logs_chk = QCheckBox("Save per-run screenshots and JSON logs")
        self.save_logs_chk.setChecked(self._settings.agent.save_run_logs)

        layout.addWidget(self.confirm_dangerous_chk)
        layout.addWidget(self.confirm_before_task_chk)
        layout.addWidget(self.save_logs_chk)
        layout.addWidget(QLabel("Blocked apps (one per line):"))
        self.blocked_apps_edit = QPlainTextEdit("\n".join(self._settings.safety.blocked_apps))
        layout.addWidget(self.blocked_apps_edit)
        layout.addWidget(QLabel("Blocked sites (one per line):"))
        self.blocked_sites_edit = QPlainTextEdit("\n".join(self._settings.safety.blocked_sites))
        layout.addWidget(self.blocked_sites_edit)

        delete_logs_btn = QPushButton("Delete all logs")
        delete_logs_btn.clicked.connect(self._on_delete_all_logs)
        layout.addWidget(delete_logs_btn)
        self.tabs.addTab(tab, "Safety")

    def _on_delete_all_logs(self) -> None:
        removed = delete_all_logs()
        QMessageBox.information(self, "Logs Deleted", f"Removed {removed} local log item(s).")

    def _build_hotkeys_tab(self) -> None:
        tab = QWidget()
        form = QFormLayout(tab)
        self.hk_emergency_edit = QLineEdit(self._settings.hotkeys.emergency_stop)
        self.hk_toggle_edit = QLineEdit(self._settings.hotkeys.toggle_window)
        self.hk_ptt_edit = QLineEdit(self._settings.hotkeys.push_to_talk)

        form.addRow("Emergency stop:", self.hk_emergency_edit)
        form.addRow("Toggle window:", self.hk_toggle_edit)
        form.addRow("Push-to-talk:", self.hk_ptt_edit)
        self.tabs.addTab(tab, "Hotkeys")

    def _populate_mics(self) -> None:
        self.mic_combo.clear()
        try:
            devices = list_input_devices()
        except Exception:
            devices = []
        if not devices:
            self.mic_combo.addItem("No microphone detected", None)
            return
        for dev in devices:
            self.mic_combo.addItem(f"{dev.name} (#{dev.index})", dev.index)

    def _toggle_api_key_visibility(self, checked: bool) -> None:
        mode = QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        self.api_key_edit.setEchoMode(mode)
        self.show_key_btn.setText("Hide" if checked else "Show")

    def _on_add_model(self) -> None:
        model_id = self.new_model_edit.text().strip()
        if model_id:
            self.models_list.addItem(model_id)
            self.new_model_edit.clear()

    def _on_remove_model(self) -> None:
        row = self.models_list.currentRow()
        if row >= 0:
            self.models_list.takeItem(row)

    def _move_model(self, delta: int) -> None:
        row = self.models_list.currentRow()
        target = row + delta
        if row < 0 or not (0 <= target < self.models_list.count()):
            return
        item = self.models_list.takeItem(row)
        self.models_list.insertItem(target, item)
        self.models_list.setCurrentRow(target)

    def _on_fetch_models(self) -> None:
        try:
            models = asyncio.run(fetch_free_vision_models(self._settings.openrouter))
        except Exception as exc:
            QMessageBox.warning(self, "Fetch Failed", str(exc))
            return
        self.models_list.clear()
        self.models_list.addItems(models)

    def _on_test_ollama(self) -> None:
        from screenpilot.config import OllamaSettings

        cfg = OllamaSettings(
            base_url=self.ollama_url_edit.text().strip() or "http://localhost:11434"
        )

        async def _probe() -> tuple[bool, list[str]]:
            prov = OllamaProvider(cfg)
            try:
                running = await prov.is_running()
                if not running:
                    return False, []
                models = await prov.list_models()
                labels = [
                    f"{m.name} ({'vision' if m.supports_vision else 'text-only'})" for m in models
                ]
                return True, labels
            finally:
                await prov.aclose()

        running, labels = asyncio.run(_probe())
        if not running:
            QMessageBox.information(self, "Ollama Status", OLLAMA_SETUP_HINT)
            return
        if not labels:
            QMessageBox.information(self, "Ollama Status", OLLAMA_SETUP_HINT)
            return
        QMessageBox.information(
            self,
            "Ollama Connected",
            "Installed Ollama models:\n" + "\n".join(f"- {lb}" for lb in labels),
        )

    def _on_benchmark_ollama(self) -> None:
        from screenpilot.config import OllamaSettings
        from screenpilot.llm.providers import benchmark_ollama_model

        cfg = OllamaSettings(
            base_url=self.ollama_url_edit.text().strip() or "http://localhost:11434",
            preferred_models=self._settings.ollama.preferred_models,
            num_ctx=self._settings.ollama.num_ctx,
            num_predict=self._settings.ollama.num_predict,
            temperature=self._settings.ollama.temperature,
            screenshot_max_width=self._settings.ollama.screenshot_max_width,
        )
        res = asyncio.run(benchmark_ollama_model(cfg))
        if not res["ok"]:
            QMessageBox.warning(self, "Benchmark Failed", str(res["error"]))
            return
        QMessageBox.information(
            self,
            "Local Model Benchmark",
            f"Model: {res['model']}\n"
            f"Average: {res['avg_s']:.2f} s/step (3 steps)\n"
            f"JSON validity rate: {res['valid_pct']:.0f}% ({res['valid_count']}/3)",
        )

    def _on_test_api_key(self) -> None:
        key = self.api_key_edit.text().strip()
        if not key:
            QMessageBox.warning(self, "API Key", "Enter an OpenRouter API key first.")
            return
        cfg = OpenRouterSettings(
            api_key=key,
            base_url=self._settings.openrouter.base_url,
            models=[self.models_list.item(i).text() for i in range(self.models_list.count())],
            max_retries=0,
            timeout_s=10.0,
        )
        model = cfg.models[0] if cfg.models else "google/gemini-2.0-flash-exp:free"

        async def _probe() -> str:
            async with OpenRouterClient(cfg) as client:
                return await client.chat(
                    [{"role": "user", "content": "Reply with OK"}],
                    model=model,
                    max_tokens=10,
                )

        try:
            reply = asyncio.run(_probe())
            QMessageBox.information(self, "Connection OK", f"Model {model} replied: {reply[:80]}")
        except Exception as exc:
            QMessageBox.warning(self, "Connection Failed", str(exc))

    def _on_tab_changed(self, index: int) -> None:
        if self.tabs.tabText(index) == "Voice":
            self._start_mic_meter()
        else:
            self._stop_mic_meter()

    def _start_mic_meter(self) -> None:
        self._stop_mic_meter()
        dev_idx = self.mic_combo.currentData()
        if dev_idx is None:
            return

        def _cb(indata: np.ndarray, _frames: int, _time_info: Any, _status: Any) -> None:
            rms = float(np.sqrt(np.mean(np.square(indata))))
            self._mic_level = min(100.0, rms * 400.0)

        try:
            self._mic_stream = sd.InputStream(
                samplerate=16000, channels=1, dtype="float32", device=dev_idx, callback=_cb
            )
            self._mic_stream.start()
            self._level_timer.start()
        except Exception:
            self._mic_stream = None

    def _stop_mic_meter(self) -> None:
        self._level_timer.stop()
        if self._mic_stream is not None:
            try:
                self._mic_stream.stop()
                self._mic_stream.close()
            except Exception:
                pass
            self._mic_stream = None
        self.mic_level_bar.setValue(0)

    def _update_level_bar(self) -> None:
        self.mic_level_bar.setValue(int(self._mic_level))

    def _on_save(self) -> None:
        self._stop_mic_meter()
        s = self._settings
        s.input.mode = self.input_mode_combo.currentText()  # type: ignore[assignment]
        s.ui.theme = self.theme_combo.currentText()  # type: ignore[assignment]
        s.ui.always_on_top = self.always_on_top_chk.isChecked()
        s.ui.start_with_os = self.start_with_os_chk.isChecked()

        api_key = self.api_key_edit.text().strip()
        s.openrouter.api_key = api_key
        if api_key:
            save_api_key(api_key)

        models = [self.models_list.item(i).text().strip() for i in range(self.models_list.count())]
        if models:
            s.openrouter.models = models

        s.ollama.base_url = self.ollama_url_edit.text().strip() or "http://localhost:11434"
        s.agent.max_steps = self.max_steps_spin.value()
        s.agent.step_delay_s = self.step_delay_spin.value()
        s.agent.confirm_dangerous = self.confirm_dangerous_chk.isChecked()
        s.agent.confirm_before_task = self.confirm_before_task_chk.isChecked()
        s.agent.save_run_logs = self.save_logs_chk.isChecked()

        s.voice.whisper_model = self.whisper_combo.currentText()  # type: ignore[assignment]
        s.voice.language = self.language_edit.text().strip() or "en"
        s.voice.push_to_talk_hotkey = self.ptt_edit.text().strip() or "<ctrl>+<shift>+space"
        s.voice.continuous_listening = self.continuous_chk.isChecked()
        wake = self.wake_word_edit.text().strip()
        s.voice.wake_word = wake or None
        s.voice.tts_enabled = self.tts_chk.isChecked()

        s.safety.blocked_apps = [
            ln.strip() for ln in self.blocked_apps_edit.toPlainText().splitlines() if ln.strip()
        ]
        s.safety.blocked_sites = [
            ln.strip() for ln in self.blocked_sites_edit.toPlainText().splitlines() if ln.strip()
        ]

        s.hotkeys.emergency_stop = self.hk_emergency_edit.text().strip() or "<ctrl>+<alt>+x"
        s.hotkeys.toggle_window = self.hk_toggle_edit.text().strip() or "<ctrl>+<alt>+s"
        s.hotkeys.push_to_talk = self.hk_ptt_edit.text().strip() or "<ctrl>+<shift>+space"

        save_settings(s, self._settings_path)
        self.accept()

    def updated_settings(self) -> Settings:
        """Return the updated `Settings` object after Save."""
        return self._settings

    def closeEvent(self, event: Any) -> None:
        self._stop_mic_meter()
        super().closeEvent(event)
