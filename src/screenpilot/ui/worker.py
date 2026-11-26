"""Qt background worker and signal bridge for Agent and VoiceService."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot

from screenpilot.core.agent import Agent, AgentCallbacks
from screenpilot.core.schema import Action
from screenpilot.llm.model_router import AllModelsFailedError


class VoiceBridge(QObject):
    """Marshals `VoiceService` background callbacks onto Qt signals."""

    listening_changed = Signal(bool)
    transcribing_changed = Signal(bool)
    transcript_received = Signal(str)
    command_received = Signal(str)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    notice_requested = Signal(str)
    emergency_stop_triggered = Signal()
    toggle_window_triggered = Signal()


class AgentWorker(QObject):
    """Executes an `Agent` run inside a dedicated `QThread` event loop."""

    status_changed = Signal(str)
    step_logged = Signal(str)
    agent_message = Signal(str)
    need_user_requested = Signal(str)
    confirm_action_requested = Signal(str)
    hide_window_requested = Signal()
    show_window_requested = Signal()
    model_updated = Signal(str, int)
    models_unavailable = Signal(str, str, float, str)
    finished = Signal(str)
    error_occurred = Signal(str)
    notice_requested = Signal(str)

    def __init__(self, agent_factory: Callable[[AgentCallbacks], Any]) -> None:
        super().__init__()
        self._agent_factory = agent_factory
        self._agent: Agent | None = None
        self._reply_event = threading.Event()
        self._reply_value = ""
        self._confirm_event = threading.Event()
        self._confirm_value = False

    def make_callbacks(self) -> AgentCallbacks:
        """Build `AgentCallbacks` wired to Qt signals."""
        return AgentCallbacks(
            on_status=self.status_changed.emit,
            on_step=self.step_logged.emit,
            on_agent_message=self.agent_message.emit,
            on_need_user=self._await_user_reply,
            on_confirm_action=self._await_confirmation,
            on_hide_window=self.hide_window_requested.emit,
            on_show_window=self.show_window_requested.emit,
            on_model_update=self.model_updated.emit,
        )

    async def _await_user_reply(self, question: str) -> str:
        self._reply_event.clear()
        self._reply_value = ""
        self.need_user_requested.emit(question)
        await asyncio.to_thread(self._reply_event.wait)
        return self._reply_value

    async def _await_confirmation(self, _action: Action, description: str) -> bool:
        self._confirm_event.clear()
        self._confirm_value = False
        self.confirm_action_requested.emit(description)
        await asyncio.to_thread(self._confirm_event.wait)
        return self._confirm_value

    def provide_user_reply(self, text: str) -> None:
        """Deliver user's answer to a pending `need_user` prompt."""
        self._reply_value = text
        self._reply_event.set()

    def provide_confirmation(self, approved: bool) -> None:
        """Deliver user's decision to a pending dangerous-action confirmation."""
        self._confirm_value = approved
        self._confirm_event.set()

    def request_stop(self) -> None:
        """Stop the active agent and unblock any pending waits."""
        if self._agent is not None:
            self._agent.request_stop()
        self._reply_value = ""
        self._reply_event.set()
        self._confirm_value = False
        self._confirm_event.set()

    def pause(self) -> None:
        """Pause the active agent."""
        if self._agent is not None:
            self._agent.pause()

    def resume(self) -> None:
        """Resume the active agent."""
        if self._agent is not None:
            self._agent.resume()

    @Slot(str)
    def run_goal(self, goal: str) -> None:
        """Run `agent.run(goal)` in a fresh asyncio event loop on the worker thread."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            self._agent = self._agent_factory(self.make_callbacks())
            result = loop.run_until_complete(self._agent.run(goal))
            self.finished.emit(result)
        except AllModelsFailedError as exc:
            self.models_unavailable.emit(str(exc), exc.details, exc.earliest_recovery_s, goal)
            self.finished.emit("Waiting for model recovery...")
        except Exception as exc:
            self.error_occurred.emit(str(exc))
            self.finished.emit(f"Error: {exc}")
        finally:
            self._agent = None
            loop.close()

    @Slot(str, object)
    def run_text_chat(self, text: str, router: Any) -> None:
        """Answer a conversational message with a text-only call (no screenshot)."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(router.initialize())
            reply = loop.run_until_complete(
                router.chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "You are ScreenPilot (Momo), a friendly desktop assistant. "
                                "Reply naturally and concisely in 1-2 sentences."
                            ),
                        },
                        {"role": "user", "content": text},
                    ],
                    max_tokens=200,
                )
            )
            model_name = router.last_working_model or "auto"
            tag = "local" if router.last_working_is_local else "free cloud"
            self.model_updated.emit(f"{model_name} ({tag})", router.daily_requests)
            self.agent_message.emit(reply)
            self.finished.emit(reply)
        except AllModelsFailedError as exc:
            self.models_unavailable.emit(str(exc), exc.details, exc.earliest_recovery_s, text)
            self.finished.emit("Waiting for model recovery...")
        except Exception as exc:
            self.error_occurred.emit(str(exc))
            self.finished.emit(f"Error: {exc}")
        finally:
            loop.close()


class AgentThreadController(QObject):
    """Owns the `QThread` and `AgentWorker` lifecycle."""

    start_goal = Signal(str)
    start_text_chat = Signal(str, object)

    def __init__(self, agent_factory: Callable[[AgentCallbacks], Any]) -> None:
        super().__init__()
        self.thread = QThread()
        self.worker = AgentWorker(agent_factory)
        self.worker.moveToThread(self.thread)
        self.start_goal.connect(self.worker.run_goal)
        self.start_text_chat.connect(self.worker.run_text_chat)
        self.thread.start()

    def run(self, goal: str) -> None:
        """Dispatch a goal to the worker thread."""
        self.start_goal.emit(goal)

    def run_text(self, text: str, router: Any) -> None:
        """Dispatch a text-only chat message to the worker thread."""
        self.start_text_chat.emit(text, router)

    def shutdown(self) -> None:
        """Stop any active run and shut down the worker thread cleanly."""
        self.worker.request_stop()
        self.thread.quit()
        self.thread.wait(2000)
