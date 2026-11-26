"""Always-on-top floating chat window for ScreenPilot."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer, Slot
from PySide6.QtGui import QKeySequence, QMouseEvent, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from screenpilot.config import Settings
from screenpilot.control.executor import Executor
from screenpilot.control.platform_utils import check_low_ram_warning, check_platform_permissions
from screenpilot.core.agent import Agent, AgentCallbacks
from screenpilot.core.planner import Planner
from screenpilot.llm.intent import classify_intent
from screenpilot.llm.model_router import ModelRouter, RouteEntry
from screenpilot.llm.openrouter_client import OpenRouterClient
from screenpilot.screen.capture import MssScreenCapturer
from screenpilot.ui.settings_dialog import SettingsDialog
from screenpilot.ui.styles import build_stylesheet
from screenpilot.ui.tray import TrayIcon
from screenpilot.ui.wizard import FirstRunWizard
from screenpilot.ui.worker import AgentThreadController, VoiceBridge
from screenpilot.voice.service import VoiceService
from screenpilot.voice.tts import TextToSpeech


class ConfirmActionDialog(QDialog):
    """Confirmation dialog for dangerous actions with countdown and voice yes/no support."""

    def __init__(
        self,
        description: str,
        timeout_s: int = 15,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Confirm Action")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self._remaining = timeout_s
        self._description = description

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("ScreenPilot wants to perform a potentially sensitive action:"))
        desc_lbl = QLabel(description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("font-weight: 600; padding: 6px 0;")
        layout.addWidget(desc_lbl)

        self._countdown_lbl = QLabel(f"Auto-denying in {self._remaining}s (say 'yes' or 'no')...")
        layout.addWidget(self._countdown_lbl)

        row = QHBoxLayout()
        allow_btn = QPushButton("Allow (Yes)", self)
        deny_btn = QPushButton("Deny (No)", self)
        allow_btn.clicked.connect(self.accept)
        deny_btn.clicked.connect(self.reject)
        row.addWidget(allow_btn)
        row.addWidget(deny_btn)
        layout.addLayout(row)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def _tick(self) -> None:
        self._remaining -= 1
        if self._remaining <= 0:
            self._timer.stop()
            self.reject()
            return
        self._countdown_lbl.setText(f"Auto-denying in {self._remaining}s (say 'yes' or 'no')...")


class ChatWindow(QMainWindow):
    """Floating 380x520 chat window connected to AgentWorker and VoiceService."""

    def __init__(
        self,
        settings: Settings,
        *,
        agent_factory: Callable[[AgentCallbacks], Any] | None = None,
        voice_service: VoiceService | None = None,
        enable_tray: bool = True,
        prompt_first_run: bool = True,
    ) -> None:
        super().__init__()
        self.settings = settings
        self._drag_pos: QPoint | None = None
        self._running = False
        self._paused = False
        self._waiting_for_user = False
        self._pending_goal: str | None = None
        self._active_confirm_dialog: ConfirmActionDialog | None = None
        self._text_override_shown = False
        models = settings.openrouter.models
        self._current_model = models[0] if models else "auto"
        self._daily_requests = 0

        self.setWindowTitle("ScreenPilot")
        self.resize(380, 520)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._apply_window_flags()

        self._root = QWidget(self)
        self._root.setObjectName("RootContainer")
        self.setCentralWidget(self._root)
        main_layout = QVBoxLayout(self._root)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self._build_header(main_layout)
        self._build_chat_area(main_layout)
        self._build_need_user_box(main_layout)
        self._build_input_area(main_layout)

        self.setStyleSheet(build_stylesheet(self.settings.ui.theme))
        self._apply_input_mode()
        self.setWindowOpacity(0.90)

        self._tts = TextToSpeech(enabled=self.settings.voice.tts_enabled)
        self._router: ModelRouter | None = None
        self._retry_timer: QTimer | None = None
        self._queued_goal: str | None = None
        self._agent_factory = agent_factory or self._default_agent_factory
        self._controller = AgentThreadController(self._agent_factory)
        self._connect_worker_signals()

        self._voice_bridge = VoiceBridge(self)
        self._connect_voice_bridge()
        self._voice_service = voice_service or self._build_voice_service()
        self._voice_service.start()

        self._tray: TrayIcon | None = None
        if enable_tray and TrayIcon.isSystemTrayAvailable():
            self._tray = TrayIcon(
                self,
                on_toggle_window=self.toggle_visibility,
                on_toggle_pause=self._toggle_pause,
                on_stop=self.stop_agent,
                on_settings=self.open_settings,
                on_quit=self._quit_app,
            )
            self._tray.show()

        self._esc_shortcut = QShortcut(QKeySequence("Esc"), self)
        self._esc_shortcut.activated.connect(self.stop_agent)

        if prompt_first_run and not self.settings.ui.first_run_completed:
            QTimer.singleShot(0, self.show_first_run_dialog)
            QTimer.singleShot(100, self._show_permission_notices)
        elif prompt_first_run:
            QTimer.singleShot(100, self._show_low_ram_notice)

    def _show_low_ram_notice(self) -> None:
        if msg := check_low_ram_warning(1.5):
            self.add_agent_bubble(msg)

    def _show_permission_notices(self) -> None:
        self._show_low_ram_notice()
        for warning in check_platform_permissions():
            self.add_step_line(warning)

    def _apply_window_flags(self) -> None:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
        if self.settings.ui.always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)

    def _build_header(self, parent_layout: QVBoxLayout) -> None:
        self._header = QWidget(self._root)
        self._header.setObjectName("HeaderBar")
        header_layout = QVBoxLayout(self._header)
        header_layout.setContentsMargins(12, 8, 10, 8)
        header_layout.setSpacing(2)

        top_row = QHBoxLayout()
        title = QLabel("ScreenPilot", self._header)
        title.setObjectName("TitleLabel")
        self._settings_btn = QPushButton("Settings", self._header)
        self._settings_btn.clicked.connect(self.open_settings)
        self._hide_btn = QPushButton("Hide", self._header)
        self._hide_btn.clicked.connect(self.hide)

        top_row.addWidget(title)
        top_row.addStretch()
        top_row.addWidget(self._settings_btn)
        top_row.addWidget(self._hide_btn)
        header_layout.addLayout(top_row)

        self._status_strip = QLabel(self._format_status_text("Idle"), self._header)
        self._status_strip.setObjectName("StatusStrip")
        header_layout.addWidget(self._status_strip)
        parent_layout.addWidget(self._header)

    def _build_chat_area(self, parent_layout: QVBoxLayout) -> None:
        self._scroll = QScrollArea(self._root)
        self._scroll.setObjectName("ChatScroll")
        self._scroll.setWidgetResizable(True)

        self._chat_list = QWidget()
        self._chat_list.setObjectName("ChatList")
        self._chat_layout = QVBoxLayout(self._chat_list)
        self._chat_layout.setContentsMargins(12, 10, 12, 10)
        self._chat_layout.setSpacing(8)
        self._chat_layout.addStretch()

        self._scroll.setWidget(self._chat_list)
        parent_layout.addWidget(self._scroll, stretch=1)

    def _build_need_user_box(self, parent_layout: QVBoxLayout) -> None:
        self._need_user_box = QFrame(self._root)
        self._need_user_box.setObjectName("NeedUserBox")
        self._need_user_box.setVisible(False)
        box_layout = QVBoxLayout(self._need_user_box)
        self._need_user_label = QLabel("", self._need_user_box)
        self._need_user_label.setWordWrap(True)
        box_layout.addWidget(self._need_user_label)

        btn_row = QHBoxLayout()
        yes_btn = QPushButton("Yes", self._need_user_box)
        no_btn = QPushButton("No", self._need_user_box)
        yes_btn.clicked.connect(lambda: self._submit_user_reply("yes"))
        no_btn.clicked.connect(lambda: self._submit_user_reply("no"))
        btn_row.addWidget(yes_btn)
        btn_row.addWidget(no_btn)
        box_layout.addLayout(btn_row)
        parent_layout.addWidget(self._need_user_box)

    def _build_input_area(self, parent_layout: QVBoxLayout) -> None:
        container = QWidget(self._root)
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(10, 6, 10, 10)
        vbox.setSpacing(6)

        self._type_instead_btn = QPushButton("Type instead", container)
        self._type_instead_btn.setFlat(True)
        self._type_instead_btn.clicked.connect(self._show_text_override)
        vbox.addWidget(self._type_instead_btn)

        self._input_row = QWidget(container)
        row = QHBoxLayout(self._input_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        self._input_box = QPlainTextEdit(self._input_row)
        self._input_box.setObjectName("PromptInput")
        self._input_box.setPlaceholderText("Ask ScreenPilot...")
        self._input_box.setFixedHeight(52)
        self._input_box.installEventFilter(self)

        self._send_btn = QPushButton("Send", self._input_row)
        self._send_btn.setObjectName("SendButton")
        self._send_btn.clicked.connect(self.submit_text_input)

        self._mic_btn = QPushButton("Mic", self._input_row)
        self._mic_btn.setObjectName("MicButton")
        self._mic_btn.setProperty("listening", False)
        self._mic_btn.pressed.connect(self._on_mic_pressed)
        self._mic_btn.released.connect(self._on_mic_released)

        self._stop_btn = QPushButton("STOP", self._input_row)
        self._stop_btn.setObjectName("StopButton")
        self._stop_btn.setVisible(False)
        self._stop_btn.clicked.connect(self.stop_agent)

        row.addWidget(self._input_box, stretch=1)
        row.addWidget(self._send_btn)
        row.addWidget(self._mic_btn)
        row.addWidget(self._stop_btn)
        vbox.addWidget(self._input_row)
        parent_layout.addWidget(container)

    def _get_or_create_router(self) -> ModelRouter:
        if self._router is None:
            client = OpenRouterClient(self.settings.openrouter)
            routes = (
                [RouteEntry(r.provider, r.model) for r in self.settings.routes]
                if self.settings.routes
                else None
            )
            self._router = ModelRouter(
                self.settings.openrouter,
                client=client,
                ollama_settings=self.settings.ollama,
                custom_providers=self.settings.custom_providers,
                routes=routes,
                on_zdr_notice=self._controller.worker.notice_requested.emit,
                on_ollama_hint=self._controller.worker.notice_requested.emit,
            )
        return self._router

    def _default_agent_factory(self, callbacks: AgentCallbacks) -> Agent:
        router = self._get_or_create_router()
        planner = Planner(router)
        capturer = MssScreenCapturer(max_width=self.settings.agent.screenshot_max_width)
        executor = Executor(move_duration=0.08, pause_s=0.02)
        return Agent(
            settings=self.settings,
            capturer=capturer,
            planner=planner,
            executor=executor,
            callbacks=callbacks,
        )

    def _build_voice_service(self) -> VoiceService:
        return VoiceService(
            self.settings.voice,
            self.settings.hotkeys,
            is_speaking_fn=lambda: self._tts.is_speaking,
            on_listening=self._voice_bridge.listening_changed.emit,
            on_transcribing=self._voice_bridge.transcribing_changed.emit,
            on_text=self._voice_bridge.transcript_received.emit,
            on_command=self._voice_bridge.command_received.emit,
            on_status=self._voice_bridge.status_changed.emit,
            on_error=self._voice_bridge.error_occurred.emit,
            on_emergency_stop=self._voice_bridge.emergency_stop_triggered.emit,
            on_toggle_window=self._voice_bridge.toggle_window_triggered.emit,
        )

    def _connect_worker_signals(self) -> None:
        w = self._controller.worker
        w.status_changed.connect(self._set_status)
        w.step_logged.connect(self.add_step_line)
        w.agent_message.connect(self._on_agent_message)
        w.need_user_requested.connect(self._on_need_user)
        w.confirm_action_requested.connect(self._on_confirm_action)
        w.hide_window_requested.connect(self._hide_for_action)
        w.show_window_requested.connect(self._show_after_action)
        w.model_updated.connect(self._on_model_updated)
        w.models_unavailable.connect(self._on_models_unavailable)
        w.finished.connect(self._on_agent_finished)
        w.error_occurred.connect(self._on_worker_error)
        w.notice_requested.connect(self._on_notice)

    def _connect_voice_bridge(self) -> None:
        vb = self._voice_bridge
        vb.listening_changed.connect(self._on_listening_changed)
        vb.transcribing_changed.connect(self._on_transcribing_changed)
        vb.transcript_received.connect(self._on_voice_transcript)
        vb.command_received.connect(self._on_voice_command)
        vb.error_occurred.connect(self._on_voice_error)
        vb.emergency_stop_triggered.connect(self.stop_agent)
        vb.toggle_window_triggered.connect(self.toggle_visibility)

    @Slot(str, str, float, str)
    def _on_models_unavailable(
        self, summary: str, details: str, recovery_s: float, goal: str
    ) -> None:
        self._queued_goal = goal
        box = QFrame(self._chat_list)
        box.setObjectName("NeedUserBox")
        v = QVBoxLayout(box)
        lbl = QLabel(summary, box)
        lbl.setWordWrap(True)
        v.addWidget(lbl)

        details_lbl = QLabel(details, box)
        details_lbl.setWordWrap(True)
        details_lbl.setVisible(False)
        v.addWidget(details_lbl)

        row = QHBoxLayout()
        det_btn = QPushButton("Details", box)
        det_btn.setCheckable(True)
        det_btn.toggled.connect(details_lbl.setVisible)
        cancel_btn = QPushButton("Cancel", box)
        row.addWidget(det_btn)
        row.addWidget(cancel_btn)
        v.addLayout(row)
        self._insert_chat_widget(box)
        self._tts.speak(summary)

        if self._retry_timer is not None:
            self._retry_timer.stop()
        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.timeout.connect(self._retry_queued_goal)
        self._retry_timer.start(max(1000, int(recovery_s * 1000)))
        cancel_btn.clicked.connect(lambda: self._cancel_queued_retry(box))

    def _cancel_queued_retry(self, box: QFrame) -> None:
        self._queued_goal = None
        if self._retry_timer is not None:
            self._retry_timer.stop()
        box.setVisible(False)

    def _retry_queued_goal(self) -> None:
        if self._queued_goal and not self._running:
            goal = self._queued_goal
            self._queued_goal = None
            self.send_user_text(goal)

    @Slot(str)
    def _on_notice(self, msg: str) -> None:
        self.add_agent_bubble(msg)

    @Slot(str)
    def _on_worker_error(self, err: str) -> None:
        self.add_agent_bubble(f"Error: {err}")
        self._tts.speak(f"Sorry, something went wrong: {err}")

    @Slot(str)
    def _on_voice_error(self, err: str) -> None:
        self.add_step_line(f"Voice: {err}")

    def _format_status_text(self, status: str) -> str:
        short_model = self._current_model.split("/")[-1]
        return f"{status}  |  {short_model}  |  {self._daily_requests} req today"

    def _set_status(self, status: str) -> None:
        self._status_strip.setText(self._format_status_text(status))

    def _on_model_updated(self, model_name: str, daily_requests: int) -> None:
        self._current_model = model_name
        self._daily_requests = daily_requests
        self._set_status("Thinking")

    def _apply_input_mode(self) -> None:
        mode = self.settings.input.mode
        if mode == "text":
            self._input_box.setVisible(True)
            self._send_btn.setVisible(True)
            self._mic_btn.setVisible(False)
            self._type_instead_btn.setVisible(False)
        elif mode == "voice":
            show_text = self._text_override_shown
            self._input_box.setVisible(show_text)
            self._send_btn.setVisible(show_text)
            self._mic_btn.setVisible(True)
            self._type_instead_btn.setVisible(not show_text)
        else:
            self._input_box.setVisible(True)
            self._send_btn.setVisible(True)
            self._mic_btn.setVisible(True)
            self._type_instead_btn.setVisible(False)

    def _show_text_override(self) -> None:
        self._text_override_shown = True
        self._apply_input_mode()
        self._input_box.setFocus()

    def show_first_run_dialog(self) -> None:
        """Launch the first-run onboarding wizard."""
        wizard = FirstRunWizard(self.settings, self)
        if wizard.exec() == QDialog.DialogCode.Accepted:
            self._apply_input_mode()
            if wizard.should_run_demo:
                self.send_user_text(wizard.demo_goal)

    def add_user_bubble(self, text: str) -> None:
        """Append a user message bubble to the chat list."""
        self._append_bubble(text, "UserBubble", Qt.AlignmentFlag.AlignRight)

    def add_agent_bubble(self, text: str) -> None:
        """Append an agent message bubble to the chat list."""
        self._append_bubble(text, "AgentBubble", Qt.AlignmentFlag.AlignLeft)

    def add_step_line(self, text: str) -> None:
        """Append a muted grey step line to the chat list."""
        lbl = QLabel(f"• {text}", self._chat_list)
        lbl.setObjectName("StepLine")
        lbl.setWordWrap(True)
        self._insert_chat_widget(lbl)

    def _append_bubble(self, text: str, obj_name: str, align: Qt.AlignmentFlag) -> None:
        lbl = QLabel(text, self._chat_list)
        lbl.setObjectName(obj_name)
        lbl.setWordWrap(True)
        lbl.setMaximumWidth(280)
        row = QHBoxLayout()
        if align == Qt.AlignmentFlag.AlignRight:
            row.addStretch()
            row.addWidget(lbl)
        else:
            row.addWidget(lbl)
            row.addStretch()
        container = QWidget(self._chat_list)
        container.setLayout(row)
        self._insert_chat_widget(container)

    def _insert_chat_widget(self, widget: QWidget) -> None:
        idx = max(0, self._chat_layout.count() - 1)
        self._chat_layout.insertWidget(idx, widget)
        QTimer.singleShot(
            0,
            lambda: self._scroll.verticalScrollBar().setValue(
                self._scroll.verticalScrollBar().maximum()
            ),
        )

    def submit_text_input(self) -> None:
        """Send text from the input box to the agent or pending `need_user` prompt."""
        text = self._input_box.toPlainText().strip()
        if not text:
            return
        self._input_box.clear()
        self.send_user_text(text)

    def send_user_text(self, text: str) -> None:
        """Process a user text command or `need_user` response."""
        self.add_user_bubble(text)
        if self._waiting_for_user:
            self._submit_user_reply(text, add_bubble=False)
            return
        if self._running:
            self._pending_goal = text
            self.add_step_line("Switching to your new request...")
            self._controller.worker.request_stop()
            return

        self._running = True
        self._stop_btn.setVisible(True)
        self.setWindowOpacity(1.0)
        self._set_status("Thinking")
        if self._agent_factory == self._default_agent_factory and classify_intent(text) == "chat":
            self._controller.run_text(text, self._get_or_create_router())
            return
        self._controller.run(text)

    def _submit_user_reply(self, reply: str, add_bubble: bool = True) -> None:
        if add_bubble:
            self.add_user_bubble(reply)
        self._waiting_for_user = False
        self._need_user_box.setVisible(False)
        self._controller.worker.provide_user_reply(reply)

    def _on_agent_message(self, text: str) -> None:
        self.add_agent_bubble(text)
        self._tts.speak(text)

    def _on_need_user(self, question: str) -> None:
        self._waiting_for_user = True
        self._need_user_label.setText(question)
        self._need_user_box.setVisible(True)
        self.add_agent_bubble(question)
        self._tts.speak(question)

    def _on_confirm_action(self, description: str) -> None:
        self._tts.speak(description)
        dlg = ConfirmActionDialog(description, timeout_s=15, parent=self)
        self._active_confirm_dialog = dlg
        approved = dlg.exec() == QDialog.DialogCode.Accepted
        self._active_confirm_dialog = None
        self._controller.worker.provide_confirmation(approved)

    def _on_agent_finished(self, result: str) -> None:
        self._running = False
        self._paused = False
        self._waiting_for_user = False
        self._need_user_box.setVisible(False)
        self._stop_btn.setVisible(False)
        self.setWindowOpacity(0.90)
        if self._pending_goal:
            next_goal = self._pending_goal
            self._pending_goal = None
            self.send_user_text(next_goal)
            return
        if not result.startswith("Stopped") and not result.startswith("Error:"):
            self._tts.speak("I am ready for the next task.")
        idle_label = (
            "Listening"
            if self._voice_service.mode == "continuous" and self._voice_service.is_listening
            else "Idle"
        )
        self._set_status(idle_label)

    def _hide_for_action(self) -> None:
        self.hide()

    def _show_after_action(self) -> None:
        self.show()
        self.raise_()

    def stop_agent(self) -> None:
        """Stop the running agent, release held inputs, and show notification."""
        self._tts.stop()
        if self._running:
            self._controller.worker.request_stop()
            self.add_step_line("Emergency stop activated.")
            if self._tray is not None:
                self._tray.showMessage("ScreenPilot", "Emergency stop activated.")

    def _toggle_pause(self) -> None:
        if not self._running:
            return
        if self._paused:
            self._paused = False
            self._controller.worker.resume()
        else:
            self._paused = True
            self._controller.worker.pause()

    def _on_mic_pressed(self) -> None:
        self._voice_service._handle_ptt_press()

    def _on_mic_released(self) -> None:
        if self._voice_service.mode == "push_to_talk":
            self._voice_service._handle_ptt_release()

    def _on_listening_changed(self, active: bool) -> None:
        self._mic_btn.setProperty("listening", active)
        self._mic_btn.style().unpolish(self._mic_btn)
        self._mic_btn.style().polish(self._mic_btn)
        if active:
            self._set_status("Listening")
        elif not self._running:
            self._set_status("Idle")

    def _on_transcribing_changed(self, active: bool) -> None:
        if active:
            self._set_status("Transcribing")
        elif not self._running:
            idle_label = (
                "Listening"
                if self._voice_service.mode == "continuous" and self._voice_service.is_listening
                else "Idle"
            )
            self._set_status(idle_label)

    def _on_voice_transcript(self, text: str) -> None:
        self.send_user_text(text)

    def _on_voice_command(self, cmd: str) -> None:
        if cmd in ("stop", "cancel"):
            self.stop_agent()
        elif cmd == "pause":
            self._paused = True
            self._controller.worker.pause()
        elif cmd == "resume":
            self._paused = False
            self._controller.worker.resume()
        elif cmd in ("yes", "no"):
            if self._active_confirm_dialog is not None:
                if cmd == "yes":
                    self._active_confirm_dialog.accept()
                else:
                    self._active_confirm_dialog.reject()
            elif self._waiting_for_user:
                self._submit_user_reply(cmd)

    def toggle_visibility(self) -> None:
        """Show or hide the floating window."""
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.raise_()
            self.activateWindow()

    def open_settings(self) -> None:
        """Open the tabbed Settings dialog and apply changes."""
        dlg = SettingsDialog(self.settings, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.settings = dlg.updated_settings()
            self._router = None
            self._tts.enabled = self.settings.voice.tts_enabled
            self.setStyleSheet(build_stylesheet(self.settings.ui.theme))
            self._apply_window_flags()
            self._apply_input_mode()
            self.show()

    def _quit_app(self) -> None:
        self.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self._input_box and event.type() == QEvent.Type.KeyPress:
            key_ev = event
            if (
                key_ev.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)  # type: ignore[attr-defined]
                and not (key_ev.modifiers() & Qt.KeyboardModifier.ShiftModifier)  # type: ignore[attr-defined]
            ):
                self.submit_text_input()
                return True
        return super().eventFilter(obj, event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() <= 64:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_pos is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_pos = None
        super().mouseReleaseEvent(event)

    def enterEvent(self, event: QEvent) -> None:
        self.setWindowOpacity(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        if not self._running:
            self.setWindowOpacity(0.90)
        super().leaveEvent(event)

    def closeEvent(self, event: Any) -> None:
        self._tts.stop()
        self._voice_service.stop()
        self._controller.shutdown()
        if self._tray is not None:
            self._tray.hide()
        super().closeEvent(event)
