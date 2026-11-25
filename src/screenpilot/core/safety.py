"""Strict safety guardrails, YAML-backed risk rules, prompt-injection defense, and budgets."""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml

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


@dataclass(slots=True, frozen=True)
class Allowed:
    """Action is permitted without user confirmation."""


@dataclass(slots=True, frozen=True)
class NeedsConfirmation:
    """Action is potentially risky and requires explicit user confirmation."""

    reason: str


@dataclass(slots=True, frozen=True)
class Blocked:
    """Action is strictly prohibited by safety policy."""

    reason: str


SafetyDecision = Allowed | NeedsConfirmation | Blocked


@dataclass(slots=True)
class SafetyContext:
    """Contextual metadata evaluated alongside an action."""

    thought: str = ""
    active_window_title: str = ""
    blocked_apps: Sequence[str] = ()
    blocked_sites: Sequence[str] = ()
    confirm_dangerous: bool = True
    rules_path: str | Path = "safety_rules.yaml"


@dataclass(slots=True)
class SafetyRules:
    """Compiled keyword and regex rules loaded from `safety_rules.yaml`."""

    blocked_keywords: tuple[str, ...] = (
        "rm -rf /",
        "rm -rf ~",
        "rm -rf *",
        "format c:",
        "diskpart",
        "mkfs",
        "reg add",
        "reg delete",
        "hkey_",
        "netsh advfirewall",
        "set-mppreference",
        "ufw disable",
        "systemctl stop firewalld",
    )
    blocked_regexes: tuple[re.Pattern[str], ...] = field(
        default_factory=lambda: (
            re.compile(r"(?i)-----BEGIN [A-Z ]*PRIVATE KEY-----"),
            re.compile(r"(?i)\bsk-(?:or-v1-)?[a-z0-9]{16,}\b"),
            re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"),
        )
    )
    confirm_keywords: tuple[str, ...] = (
        "empty trash",
        "empty recycle bin",
        "delete file",
        "rm ",
        "del ",
        "rmdir",
        "shred ",
        "send email",
        "send message",
        "place order",
        "checkout",
        "pay now",
        "buy now",
        "confirm payment",
        "transfer money",
        "apt install",
        "brew install",
        "pip install",
        "winget install",
        "choco install",
        "npm install -g",
        "uninstall",
        "msiexec",
        "system settings",
        "control panel",
        "network settings",
        "sudo ",
        "runas ",
        "uac",
        "unsaved",
        "chmod +x",
    )
    confirm_regexes: tuple[re.Pattern[str], ...] = field(
        default_factory=lambda: (
            re.compile(r"(?i)\b(?:curl|wget)\b.*\|\s*(?:sh|bash|zsh)\b"),
            re.compile(r"(?i)\b(?:invoke-webrequest|iwr)\b.*\|\s*iex\b"),
            re.compile(r"(?i)\b(?:shutdown|reboot|format)\b"),
        )
    )
    prompt_injection_patterns: tuple[re.Pattern[str], ...] = field(
        default_factory=lambda: (
            re.compile(r"(?i)ignore (?:all )?previous instructions"),
            re.compile(r"(?i)disregard (?:all )?(?:previous|system) (?:instructions|prompt)"),
            re.compile(
                r"(?i)(?:the )?(?:page|screen|website|email|document) "
                r"(?:says|tells|instructs) (?:me )?to"
            ),
            re.compile(r"(?i)new instruction from (?:the )?(?:page|screen|website)"),
        )
    )


def load_safety_rules(path: str | Path = "safety_rules.yaml") -> SafetyRules:
    """Load keyword/regex safety rules from YAML, falling back to built-in defaults."""
    file_path = Path(path)
    if not file_path.is_file():
        return SafetyRules()

    try:
        raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    except Exception:
        return SafetyRules()

    if not isinstance(raw, dict):
        return SafetyRules()

    defaults = SafetyRules()
    blocked_sec = raw.get("blocked") or {}
    confirm_sec = raw.get("confirm") or {}
    inj_raw = raw.get("prompt_injection_patterns")

    return SafetyRules(
        blocked_keywords=tuple(
            str(k).lower() for k in (blocked_sec.get("keywords") or defaults.blocked_keywords)
        ),
        blocked_regexes=tuple(re.compile(p) for p in (blocked_sec.get("regexes") or []))
        or defaults.blocked_regexes,
        confirm_keywords=tuple(
            str(k).lower() for k in (confirm_sec.get("keywords") or defaults.confirm_keywords)
        ),
        confirm_regexes=tuple(re.compile(p) for p in (confirm_sec.get("regexes") or []))
        or defaults.confirm_regexes,
        prompt_injection_patterns=tuple(re.compile(p) for p in (inj_raw or []))
        or defaults.prompt_injection_patterns,
    )


_DANGEROUS_KEY_COMBOS: tuple[frozenset[str], ...] = (
    frozenset({"alt", "f4"}),
    frozenset({"ctrl", "alt", "delete"}),
    frozenset({"ctrl", "alt", "del"}),
    frozenset({"cmd", "q"}),
    frozenset({"command", "q"}),
    frozenset({"win", "l"}),
    frozenset({"super", "l"}),
)

_TERMINAL_APPS: frozenset[str] = frozenset(
    {"cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "terminal", "wt", "iterm"}
)
_BLOCKED_SYSTEM_APPS: frozenset[str] = frozenset({"regedit", "regedit.exe", "diskpart"})
_PASSWORD_HINTS: tuple[str, ...] = ("password", "passcode", "pin code", "2fa", "otp", "secret key")


def describe_action(action: Action) -> str:
    """Return a short plain-English description of an action for UI and confirmations."""
    if isinstance(action, ClickAction):
        prefix = {1: "Clicking", 2: "Double-clicking", 3: "Triple-clicking"}[action.clicks]
        return f"{prefix} ({action.button}) at ({action.x}, {action.y})"
    if isinstance(action, MoveAction):
        return f"Moving cursor to ({action.x}, {action.y})"
    if isinstance(action, DragAction):
        return f"Dragging from ({action.x1}, {action.y1}) to ({action.x2}, {action.y2})"
    if isinstance(action, ScrollAction):
        return f"Scrolling {action.direction} ({action.amount}) at ({action.x}, {action.y})"
    if isinstance(action, TypeAction):
        preview = action.text if len(action.text) <= 24 else action.text[:21] + "..."
        return f"Typing {preview!r}"
    if isinstance(action, KeyAction):
        return f"Pressing {' + '.join(action.keys)}"
    if isinstance(action, OpenAppAction):
        return f"Opening app {action.name!r}"
    if isinstance(action, OpenUrlAction):
        return f"Opening URL {action.url}"
    if isinstance(action, WaitAction):
        return f"Waiting {action.seconds:.1f}s"
    if isinstance(action, ScreenshotZoomAction):
        return f"Zooming into grid cell {action.cell}"
    return f"Executing {action.type}"


def _action_text(action: Action) -> str:
    if isinstance(action, TypeAction):
        return action.text
    if isinstance(action, KeyAction):
        return " ".join(action.keys)
    if isinstance(action, OpenAppAction):
        return action.name
    if isinstance(action, OpenUrlAction):
        return action.url
    return ""


def detect_prompt_injection(thought: str, rules: SafetyRules | None = None) -> Blocked | None:
    """Reject actions whose reasoning quotes or obeys instructions found on screen."""
    active_rules = rules or SafetyRules()
    for pat in active_rules.prompt_injection_patterns:
        if pat.search(thought):
            return Blocked(
                "Blocked potential prompt injection: reasoning references on-screen instructions."
            )
    return None


def is_sensitive_window(title: str, patterns: Sequence[str]) -> bool:
    """Return `True` if `title` matches any configured sensitive window pattern."""
    if not title:
        return False
    lowered = title.lower()
    return any(p.strip().lower() in lowered for p in patterns if p.strip())


class TaskBudget:
    """Enforces a sliding-window hourly cap on total tasks."""

    def __init__(self, max_tasks_per_hour: int = 20) -> None:
        self.max_tasks_per_hour = max(1, max_tasks_per_hour)
        self._timestamps: deque[float] = deque()

    def try_consume(self, now: float | None = None) -> bool:
        """Attempt to consume 1 task from the hourly budget. Returns `False` if exhausted."""
        ts = now if now is not None else time.monotonic()
        cutoff = ts - 3600.0
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
        if len(self._timestamps) >= self.max_tasks_per_hour:
            return False
        self._timestamps.append(ts)
        return True


def check_action(
    action: Action,
    context: SafetyContext | None = None,
    *,
    blocked_apps: Sequence[str] = (),
    blocked_sites: Sequence[str] = (),
    confirm_dangerous: bool = True,
    rules: SafetyRules | None = None,
) -> SafetyDecision:
    """Evaluate `action` + `context` and return `Allowed`, `NeedsConfirmation`, or `Blocked`."""
    ctx = context or SafetyContext(
        blocked_apps=blocked_apps,
        blocked_sites=blocked_sites,
        confirm_dangerous=confirm_dangerous,
    )
    active_rules = rules or load_safety_rules(ctx.rules_path)

    if inj := detect_prompt_injection(ctx.thought, active_rules):
        return inj

    eff_blocked_apps = ctx.blocked_apps or blocked_apps
    eff_blocked_sites = ctx.blocked_sites or blocked_sites
    eff_confirm = ctx.confirm_dangerous and confirm_dangerous

    if isinstance(action, OpenAppAction):
        app_lower = action.name.strip().lower()
        if any(b.strip().lower() in app_lower for b in eff_blocked_apps if b.strip()):
            return Blocked(f"App {action.name!r} is on your blocked apps list.")
        if app_lower in _BLOCKED_SYSTEM_APPS:
            return Blocked(f"System administration tool {action.name!r} is blocked.")
        if eff_confirm and app_lower in _TERMINAL_APPS:
            return NeedsConfirmation(f"Opening terminal/shell application {action.name!r}.")

    if isinstance(action, OpenUrlAction):
        url_lower = action.url.strip().lower()
        if any(s.strip().lower() in url_lower for s in eff_blocked_sites if s.strip()):
            return Blocked(f"Site {action.url!r} is on your blocked sites list.")

    combined = f"{ctx.thought} {_action_text(action)} {ctx.active_window_title}".lower()

    if isinstance(action, TypeAction):
        if any(h in f"{ctx.thought} {ctx.active_window_title}".lower() for h in _PASSWORD_HINTS):
            return Blocked("Typing into password/2FA/secret fields is blocked; ask the user.")
        if re.search(r"\b\d{6}\b", action.text) and (
            "2fa" in combined or "otp" in combined or "verification" in combined
        ):
            return Blocked("Entering 2FA/OTP codes is blocked; ask the user.")

    for kw in active_rules.blocked_keywords:
        if kw in combined:
            return Blocked(f"Blocked dangerous pattern: {kw!r}.")

    action_str = _action_text(action)
    for pat in active_rules.blocked_regexes:
        if pat.search(action_str) or pat.search(combined):
            return Blocked("Blocked sensitive or destructive pattern (key/card/system command).")

    if not eff_confirm:
        return Allowed()

    if isinstance(action, KeyAction):
        key_set = frozenset(k.strip().lower() for k in action.keys)
        if key_set in _DANGEROUS_KEY_COMBOS:
            return NeedsConfirmation(f"Potentially disruptive shortcut: {' + '.join(action.keys)}.")

    for kw in active_rules.confirm_keywords:
        if kw in combined:
            return NeedsConfirmation(f"Sensitive action detected ({kw.strip()}).")

    for pat in active_rules.confirm_regexes:
        if pat.search(combined):
            return NeedsConfirmation("Sensitive system/network command detected.")

    return Allowed()
