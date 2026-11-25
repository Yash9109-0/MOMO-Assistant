"""Global hotkey listener powered by pynput (push-to-talk, toggle, emergency stop)."""

from __future__ import annotations

from collections.abc import Callable

from loguru import logger
from pynput import keyboard


def _safe_parse_hotkey(spec: str) -> set[keyboard.Key | keyboard.KeyCode]:
    """Parse a pynput hotkey string, wrapping bare multi-char keys like `space`."""
    parts = [p.strip() for p in spec.split("+") if p.strip()]
    normalized_parts = [
        f"<{p}>" if len(p) > 1 and not (p.startswith("<") and p.endswith(">")) else p for p in parts
    ]
    normalized_spec = "+".join(normalized_parts)
    try:
        return set(keyboard.HotKey.parse(normalized_spec))
    except ValueError as exc:
        logger.warning("Invalid hotkey {!r} ({}); disabling binding.", spec, exc)
        return set()


class HotkeyManager:
    """Manages global hotkeys for push-to-talk, window toggle, and emergency stop."""

    def __init__(
        self,
        *,
        emergency_stop: str = "<ctrl>+<alt>+x",
        toggle_window: str = "<ctrl>+<alt>+s",
        push_to_talk: str = "<ctrl>+<shift>+<space>",
        on_emergency_stop: Callable[[], None] | None = None,
        on_toggle_window: Callable[[], None] | None = None,
        on_ptt_press: Callable[[], None] | None = None,
        on_ptt_release: Callable[[], None] | None = None,
    ) -> None:
        self._emergency_hotkey_str = emergency_stop
        self._toggle_hotkey_str = toggle_window
        self._ptt_hotkey_str = push_to_talk

        self._on_emergency_stop = on_emergency_stop
        self._on_toggle_window = on_toggle_window
        self._on_ptt_press = on_ptt_press
        self._on_ptt_release = on_ptt_release

        self._listener: keyboard.Listener | None = None
        self._pressed: set[keyboard.Key | keyboard.KeyCode] = set()
        self._ptt_active = False

        self._ptt_keys = _safe_parse_hotkey(self._ptt_hotkey_str)
        self._emergency_hk = keyboard.HotKey(
            list(_safe_parse_hotkey(self._emergency_hotkey_str)),
            self._handle_emergency_stop,
        )
        self._toggle_hk = keyboard.HotKey(
            list(_safe_parse_hotkey(self._toggle_hotkey_str)),
            self._handle_toggle_window,
        )

    def _handle_emergency_stop(self) -> None:
        if self._on_emergency_stop is not None:
            self._on_emergency_stop()

    def _handle_toggle_window(self) -> None:
        if self._on_toggle_window is not None:
            self._on_toggle_window()

    def _on_press(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key is None or self._listener is None:
            return
        canonical = self._listener.canonical(key)
        self._pressed.add(canonical)
        self._emergency_hk.press(canonical)
        self._toggle_hk.press(canonical)

        if not self._ptt_active and self._ptt_keys.issubset(self._pressed):
            self._ptt_active = True
            if self._on_ptt_press is not None:
                self._on_ptt_press()

    def _on_release(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key is None or self._listener is None:
            return
        canonical = self._listener.canonical(key)
        self._pressed.discard(canonical)
        self._emergency_hk.release(canonical)
        self._toggle_hk.release(canonical)

        if self._ptt_active and not self._ptt_keys.issubset(self._pressed):
            self._ptt_active = False
            if self._on_ptt_release is not None:
                self._on_ptt_release()

    def start(self) -> bool:
        """Start the global hotkey listener. Returns `False` if unavailable."""
        if self._listener is not None:
            return True
        try:
            self._listener = keyboard.Listener(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            self._listener.start()
            return True
        except Exception as exc:
            self._listener = None
            logger.warning("Global hotkeys unavailable ({}).", exc)
            return False

    def stop(self) -> None:
        """Stop the global hotkey listener."""
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        self._pressed.clear()
        self._ptt_active = False
