"""Core observe-plan-act-verify agent loop with safety, privacy, and stop controls."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from loguru import logger

from screenpilot.config import Settings
from screenpilot.control.executor import Executor
from screenpilot.control.platform_utils import get_active_window_title
from screenpilot.core.history import RunHistory
from screenpilot.core.planner import Planner
from screenpilot.core.safety import (
    Blocked,
    NeedsConfirmation,
    SafetyContext,
    TaskBudget,
    check_action,
    describe_action,
    detect_prompt_injection,
    is_sensitive_window,
)
from screenpilot.core.schema import Action, ScreenshotZoomAction
from screenpilot.screen.capture import CapturedFrame, ScreenCapturer
from screenpilot.screen.overlay import blur_regions, draw_grid, zoom_refine


@dataclass(slots=True)
class AgentCallbacks:
    """Callbacks invoked by `Agent` to update UI/logs and request confirmations."""

    on_status: Callable[[str], None] | None = None
    on_step: Callable[[str], None] | None = None
    on_agent_message: Callable[[str], None] | None = None
    on_need_user: Callable[[str], Awaitable[str]] | None = None
    on_confirm_action: Callable[[Action, str], Awaitable[bool]] | None = None
    on_hide_window: Callable[[], None] | None = None
    on_show_window: Callable[[], None] | None = None
    on_model_update: Callable[[str, int], None] | None = None


class Agent:
    """Runs the observe -> plan -> act -> verify loop within safety and step limits."""

    def __init__(
        self,
        settings: Settings,
        capturer: ScreenCapturer,
        planner: Planner,
        executor: Executor,
        callbacks: AgentCallbacks | None = None,
        task_budget: TaskBudget | None = None,
    ) -> None:
        self.settings = settings
        self.capturer = capturer
        self.planner = planner
        self.executor = executor
        self.callbacks = callbacks or AgentCallbacks()
        self.task_budget = task_budget or TaskBudget(settings.agent.max_tasks_per_hour)
        self._stop_requested = False
        self._paused = False
        self._stop_event: asyncio.Event | None = None

    def request_stop(self) -> None:
        """Signal the agent loop to halt immediately and release held inputs."""
        self._stop_requested = True
        self._paused = False
        self.executor.release_all_inputs()
        if self._stop_event is not None:
            self._stop_event.set()

    def pause(self) -> None:
        """Pause the agent loop before the next step."""
        self._paused = True
        self._emit_status("Paused")

    def resume(self) -> None:
        """Resume a paused agent loop."""
        self._paused = False

    def _emit_status(self, status: str) -> None:
        if self.callbacks.on_status is not None:
            self.callbacks.on_status(status)

    def _emit_step(self, text: str) -> None:
        if self.callbacks.on_step is not None:
            self.callbacks.on_step(text)

    def _emit_message(self, text: str) -> None:
        if self.callbacks.on_agent_message is not None:
            self.callbacks.on_agent_message(text)

    async def _interruptible_sleep(self, seconds: float) -> None:
        if seconds <= 0 or self._stop_requested:
            return
        if self._stop_event is None:
            await asyncio.sleep(seconds)
            return
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)
        except TimeoutError:
            pass

    async def _wait_if_paused(self) -> None:
        while self._paused and not self._stop_requested:
            await self._interruptible_sleep(0.1)

    async def run(self, goal: str) -> str:
        """Execute the agent loop for `goal` until done, stopped, failed, or max_steps."""
        if not self.task_budget.try_consume():
            msg = (
                f"Hourly task limit reached ({self.settings.agent.max_tasks_per_hour} tasks/hour)."
            )
            self._emit_message(msg)
            return msg

        self._stop_requested = False
        self._paused = False
        self._stop_event = asyncio.Event()
        history = RunHistory(save_run_logs=self.settings.agent.save_run_logs)
        zoomed_frame: CapturedFrame | None = None
        current_goal = goal

        try:
            for step_idx in range(1, self.settings.agent.max_steps + 1):
                await self._wait_if_paused()
                if self._stop_requested:
                    self._emit_status("Idle")
                    self._emit_message("Stopped by user.")
                    return "Stopped by user."

                active_title = get_active_window_title()
                if self.settings.safety.pause_on_sensitive_window and is_sensitive_window(
                    active_title, self.settings.safety.sensitive_window_patterns
                ):
                    if self.callbacks.on_show_window is not None:
                        self.callbacks.on_show_window()
                    self._emit_status("Waiting for you")
                    q = (
                        f"Sensitive window detected ({active_title!r}). "
                        "Reply 'yes' to allow screenshot capture or 'no' to cancel."
                    )
                    if self.callbacks.on_need_user is None:
                        self._emit_message(q)
                        return q
                    ans = await self.callbacks.on_need_user(q)
                    if self._stop_requested or ans.strip().lower() not in ("y", "yes"):
                        self._emit_message("Cancelled due to sensitive window.")
                        return "Cancelled due to sensitive window."

                if self.callbacks.on_hide_window is not None:
                    self.callbacks.on_hide_window()
                    await self._interruptible_sleep(0.15)

                frame = zoomed_frame or self.capturer.capture_screen()
                zoomed_frame = None

                obs_image = blur_regions(frame.image, self.settings.safety.blur_regions)
                if self.settings.agent.use_grid_overlay:
                    obs_image = draw_grid(obs_image)

                obs_frame = CapturedFrame(
                    image=obs_image,
                    original_size=frame.original_size,
                    scaled_size=frame.scaled_size,
                    monitor_offset=frame.monitor_offset,
                    scale_factor=frame.scale_factor,
                    timestamp=frame.timestamp,
                )

                self._emit_status("Thinking")
                reply = await self.planner.plan(current_goal, obs_frame, history.steps)

                if self.callbacks.on_model_update is not None:
                    model_name = self.planner.router.last_working_model or "auto"
                    self.callbacks.on_model_update(model_name, self.planner.router.daily_requests)

                history.add_step(
                    step_idx,
                    f"Step {step_idx} ({reply.status}): {reply.thought}",
                    frame=obs_frame,
                    payload=reply.model_dump(mode="json"),
                )

                if inj := detect_prompt_injection(reply.thought):
                    self._emit_step(f"Blocked: {inj.reason}")
                    self._emit_message(inj.reason)
                    return inj.reason

                if reply.status == "done":
                    msg = reply.message or "Task completed."
                    self._emit_status("Idle")
                    self._emit_message(msg)
                    return msg

                if reply.status == "failed":
                    msg = reply.message or "Task failed."
                    self._emit_status("Idle")
                    self._emit_message(msg)
                    return msg

                if reply.status == "need_user":
                    question = reply.message or "Input required to continue."
                    if self.callbacks.on_show_window is not None:
                        self.callbacks.on_show_window()
                    self._emit_status("Waiting for you")
                    if self.callbacks.on_need_user is None:
                        self._emit_message(question)
                        return question
                    answer = await self.callbacks.on_need_user(question)
                    if self._stop_requested:
                        self._emit_status("Idle")
                        return "Stopped by user."
                    history.add_step(step_idx, f"User replied: {answer}")
                    current_goal = f"{goal}\nUser clarification: {answer}"
                    continue

                self._emit_status("Acting")
                ctx = SafetyContext(
                    thought=reply.thought,
                    active_window_title=get_active_window_title(),
                    blocked_apps=self.settings.safety.blocked_apps,
                    blocked_sites=self.settings.safety.blocked_sites,
                    confirm_dangerous=self.settings.agent.confirm_dangerous,
                    rules_path=self.settings.safety.rules_path,
                )

                for action in reply.actions:
                    if self._stop_requested:
                        break
                    desc = describe_action(action)
                    decision = check_action(action, ctx)
                    if isinstance(decision, Blocked):
                        self._emit_step(f"Blocked: {decision.reason}")
                        history.add_step(step_idx, f"Blocked ({desc}): {decision.reason}")
                        continue
                    if isinstance(decision, NeedsConfirmation):
                        if self.callbacks.on_show_window is not None:
                            self.callbacks.on_show_window()
                        self._emit_status("Waiting for you")
                        approved = (
                            await self.callbacks.on_confirm_action(
                                action, f"{desc}\nReason: {decision.reason}"
                            )
                            if self.callbacks.on_confirm_action is not None
                            else False
                        )
                        if not approved:
                            self._emit_step(f"Declined: {desc}")
                            history.add_step(step_idx, f"User declined: {desc}")
                            continue
                        if self.callbacks.on_hide_window is not None:
                            self.callbacks.on_hide_window()
                            await self._interruptible_sleep(0.1)

                    self._emit_step(desc)
                    if isinstance(action, ScreenshotZoomAction):
                        zoomed_frame = zoom_refine(frame, action.cell)
                        continue

                    result = self.executor.execute(action, frame)
                    if not result.ok:
                        logger.warning("Action failed ({}): {}", desc, result.error)
                        history.add_step(step_idx, f"Action failed ({desc}): {result.error}")

                await self._interruptible_sleep(self.settings.agent.step_delay_s)

            limit_msg = f"Reached max_steps limit ({self.settings.agent.max_steps})."
            self._emit_status("Idle")
            self._emit_message(limit_msg)
            return limit_msg
        finally:
            if self.callbacks.on_show_window is not None:
                self.callbacks.on_show_window()
            self._emit_status("Idle")
