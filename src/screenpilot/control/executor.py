"""Local mouse and keyboard action executor backed by pyautogui and pyperclip."""

from __future__ import annotations

import shutil
import subprocess
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pyautogui
import pyperclip

from screenpilot.control.keys import InvalidKeyError, normalize_keys
from screenpilot.control.platform_utils import (
    get_os_name,
    get_paste_modifier,
    resolve_app_candidates,
    warn_if_wayland,
)
from screenpilot.core.safety import (
    Allowed,
    Blocked,
    NeedsConfirmation,
    SafetyDecision,
    check_action,
)
from screenpilot.core.schema import (
    Action,
    ClickAction,
    DragAction,
    KeyAction,
    MoveAction,
    OpenAppAction,
    OpenUrlAction,
    ScreenshotZoomAction,
    ScrollAction,
    TypeAction,
    WaitAction,
)
from screenpilot.screen.capture import CapturedFrame
from screenpilot.screen.coords import normalized_to_screen


@dataclass(slots=True)
class ActionResult:
    """Result of executing a single desktop action."""

    ok: bool
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


def _clamp_to_frame(sx: int, sy: int, frame: CapturedFrame) -> tuple[int, int]:
    """Clamp screen coordinates to the logical bounds of `frame`."""
    ox, oy = frame.monitor_offset
    logical_w = max(1, round(frame.original_size[0] / frame.scale_factor))
    logical_h = max(1, round(frame.original_size[1] / frame.scale_factor))
    cx = max(ox, min(ox + logical_w - 1, sx))
    cy = max(oy, min(oy + logical_h - 1, sy))
    return cx, cy


class Executor:
    """Executes validated `Action` objects via `pyautogui`, `pyperclip`, and OS launchers."""

    def __init__(
        self,
        move_duration: float = 0.25,
        pause_s: float = 0.1,
        safety_checker: Callable[[Action], SafetyDecision | str] = check_action,
    ) -> None:
        self.move_duration = move_duration
        self.pause_s = pause_s
        self.safety_checker = safety_checker
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = pause_s
        warn_if_wayland()

    def release_all_inputs(self) -> None:
        """Release any held modifier keys and mouse buttons on emergency stop."""
        for key in ("ctrl", "alt", "shift", "win", "command"):
            try:
                pyautogui.keyUp(key)
            except Exception:
                pass
        for button in ("left", "right", "middle"):
            try:
                pyautogui.mouseUp(button=button)
            except Exception:
                pass

    def execute(self, action: Action, frame: CapturedFrame | None = None) -> ActionResult:
        """Execute a single action after passing through `core.safety.check_action()`."""
        decision = self.safety_checker(action)
        if decision == "blocked" or isinstance(decision, Blocked):
            reason = (
                decision.reason if isinstance(decision, Blocked) else "Blocked by safety guard."
            )
            return ActionResult(
                ok=False,
                error=reason,
                details={"safety": "blocked", "type": action.type},
            )
        if decision == "confirm" or isinstance(decision, NeedsConfirmation):
            reason = (
                decision.reason
                if isinstance(decision, NeedsConfirmation)
                else "Action requires user confirmation before execution."
            )
            return ActionResult(
                ok=False,
                error=reason,
                details={"safety": "confirm", "type": action.type},
            )
        if not (decision == "allowed" or isinstance(decision, Allowed)):
            return ActionResult(ok=False, error="Unknown safety decision.")

        try:
            return self._dispatch(action, frame)
        except pyautogui.FailSafeException as exc:
            return ActionResult(
                ok=False,
                error=f"PyAutoGUI fail-safe triggered (cursor moved to corner): {exc}",
                details={"type": action.type, "failsafe": True},
            )
        except InvalidKeyError as exc:
            return ActionResult(ok=False, error=str(exc), details={"type": action.type})
        except Exception as exc:
            return ActionResult(ok=False, error=str(exc), details={"type": action.type})

    def _dispatch(self, action: Action, frame: CapturedFrame | None) -> ActionResult:
        if isinstance(action, ClickAction):
            return self._exec_click(action, frame)
        if isinstance(action, MoveAction):
            return self._exec_move(action, frame)
        if isinstance(action, DragAction):
            return self._exec_drag(action, frame)
        if isinstance(action, ScrollAction):
            return self._exec_scroll(action, frame)
        if isinstance(action, TypeAction):
            return self._exec_type(action)
        if isinstance(action, KeyAction):
            return self._exec_key(action)
        if isinstance(action, OpenAppAction):
            return self._exec_open_app(action)
        if isinstance(action, OpenUrlAction):
            return self._exec_open_url(action)
        if isinstance(action, WaitAction):
            time.sleep(action.seconds)
            return ActionResult(ok=True, details={"type": "wait", "seconds": action.seconds})
        if isinstance(action, ScreenshotZoomAction):
            return ActionResult(
                ok=True,
                details={"type": "screenshot_zoom", "cell": action.cell},
            )
        return ActionResult(ok=False, error=f"Unsupported action type: {action.type}")

    def _to_screen(self, x: int, y: int, frame: CapturedFrame | None) -> tuple[int, int]:
        if frame is None:
            raise ValueError("CapturedFrame is required for coordinate-based actions.")
        sx, sy = normalized_to_screen(x, y, frame)
        return _clamp_to_frame(sx, sy, frame)

    def _exec_click(self, action: ClickAction, frame: CapturedFrame | None) -> ActionResult:
        sx, sy = self._to_screen(action.x, action.y, frame)
        pyautogui.moveTo(sx, sy, duration=self.move_duration)
        pyautogui.click(x=sx, y=sy, clicks=action.clicks, button=action.button)
        return ActionResult(
            ok=True,
            details={
                "type": "click",
                "x": sx,
                "y": sy,
                "button": action.button,
                "clicks": action.clicks,
            },
        )

    def _exec_move(self, action: MoveAction, frame: CapturedFrame | None) -> ActionResult:
        sx, sy = self._to_screen(action.x, action.y, frame)
        pyautogui.moveTo(sx, sy, duration=self.move_duration)
        return ActionResult(ok=True, details={"type": "move", "x": sx, "y": sy})

    def _exec_drag(self, action: DragAction, frame: CapturedFrame | None) -> ActionResult:
        sx1, sy1 = self._to_screen(action.x1, action.y1, frame)
        sx2, sy2 = self._to_screen(action.x2, action.y2, frame)
        pyautogui.moveTo(sx1, sy1, duration=self.move_duration)
        pyautogui.dragTo(sx2, sy2, duration=action.duration, button="left")
        return ActionResult(
            ok=True,
            details={"type": "drag", "from": (sx1, sy1), "to": (sx2, sy2)},
        )

    def _exec_scroll(self, action: ScrollAction, frame: CapturedFrame | None) -> ActionResult:
        sx, sy = self._to_screen(action.x, action.y, frame)
        pyautogui.moveTo(sx, sy, duration=self.move_duration)
        if action.direction == "up":
            pyautogui.scroll(action.amount, x=sx, y=sy)
        elif action.direction == "down":
            pyautogui.scroll(-action.amount, x=sx, y=sy)
        elif action.direction == "left":
            pyautogui.hscroll(-action.amount, x=sx, y=sy)
        else:
            pyautogui.hscroll(action.amount, x=sx, y=sy)
        return ActionResult(
            ok=True,
            details={"type": "scroll", "x": sx, "y": sy, "direction": action.direction},
        )

    def _exec_type(self, action: TypeAction) -> ActionResult:
        use_paste = (not action.text.isascii()) or len(action.text) > 30
        if not use_paste:
            pyautogui.write(action.text, interval=0.02)
            return ActionResult(ok=True, details={"type": "type", "method": "typewrite"})

        previous_clipboard: str | None = None
        try:
            previous_clipboard = pyperclip.paste()
        except Exception:
            previous_clipboard = None

        try:
            pyperclip.copy(action.text)
            pyautogui.hotkey(get_paste_modifier(), "v")
        finally:
            if previous_clipboard is not None:
                try:
                    pyperclip.copy(previous_clipboard)
                except Exception:
                    pass

        return ActionResult(ok=True, details={"type": "type", "method": "paste"})

    def _exec_key(self, action: KeyAction) -> ActionResult:
        norm_keys = normalize_keys(action.keys)
        if len(norm_keys) == 1:
            pyautogui.press(norm_keys[0])
        else:
            pyautogui.hotkey(*norm_keys)
        return ActionResult(ok=True, details={"type": "key", "keys": norm_keys})

    def _exec_open_app(self, action: OpenAppAction) -> ActionResult:
        os_name = get_os_name()
        name = action.name.strip()
        candidates = resolve_app_candidates(name, os_name=os_name)
        launched = candidates[0]

        if os_name == "windows":
            for cand in candidates:
                if shutil.which(cand):
                    subprocess.Popen([cand], shell=False)
                    launched = cand
                    break
            else:
                subprocess.Popen(["cmd", "/c", "start", "", candidates[0]], shell=False)
        elif os_name == "macos":
            subprocess.Popen(["open", "-a", candidates[0]])
        else:
            for cand in candidates:
                if exe := shutil.which(cand):
                    subprocess.Popen([exe])
                    launched = cand
                    break
            else:
                if shutil.which("gtk-launch"):
                    subprocess.Popen(["gtk-launch", candidates[0]])
                elif shutil.which("xdg-open"):
                    subprocess.Popen(["xdg-open", candidates[0]])
                else:
                    raise FileNotFoundError(f"Could not find launcher or executable for {name!r}")
        return ActionResult(
            ok=True,
            details={"type": "open_app", "name": launched, "os": os_name},
        )

    def _exec_open_url(self, action: OpenUrlAction) -> ActionResult:
        opened = webbrowser.open(action.url, new=2)
        if not opened:
            return ActionResult(ok=False, error=f"Failed to open URL: {action.url}")
        return ActionResult(ok=True, details={"type": "open_url", "url": action.url})
