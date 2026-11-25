"""Unit tests for core.schema action models and parse_model_reply."""

from __future__ import annotations

import pytest

from screenpilot.core.schema import (
    ClickAction,
    DragAction,
    KeyAction,
    ModelReplyParseError,
    OpenAppAction,
    OpenUrlAction,
    ScreenshotZoomAction,
    ScrollAction,
    TypeAction,
    WaitAction,
    parse_model_reply,
)


def test_parse_valid_reply_with_actions() -> None:
    """Valid JSON reply parses into typed Action models."""
    raw = """
    {
      "thought": "Clicking the search bar and typing query.",
      "status": "continue",
      "actions": [
        {"type": "click", "x": 500, "y": 120, "button": "left", "clicks": 1},
        {"type": "type", "text": "hello world"},
        {"type": "key", "keys": ["enter"]}
      ]
    }
    """
    reply = parse_model_reply(raw)
    assert reply.status == "continue"
    assert len(reply.actions) == 3
    assert isinstance(reply.actions[0], ClickAction)
    assert isinstance(reply.actions[1], TypeAction)
    assert isinstance(reply.actions[2], KeyAction)


def test_parse_all_remaining_action_types() -> None:
    """All action types in the discriminated union validate cleanly."""
    raw1 = """{
      "thought": "Testing drag, scroll, and wait.",
      "status": "continue",
      "actions": [
        {"type": "drag", "x1": 10, "y1": 20, "x2": 300, "y2": 400, "duration": 0.5},
        {"type": "scroll", "x": 500, "y": 500, "direction": "down", "amount": 5},
        {"type": "wait", "seconds": 2.0}
      ]
    }"""
    r1 = parse_model_reply(raw1)
    assert isinstance(r1.actions[0], DragAction)
    assert isinstance(r1.actions[1], ScrollAction)
    assert isinstance(r1.actions[2], WaitAction)

    raw2 = """{
      "thought": "Testing app, url, and zoom.",
      "status": "continue",
      "actions": [
        {"type": "open_app", "name": "notepad"},
        {"type": "open_url", "url": "https://example.com"},
        {"type": "screenshot_zoom", "cell": "C4"}
      ]
    }"""
    r2 = parse_model_reply(raw2)
    assert isinstance(r2.actions[0], OpenAppAction)
    assert isinstance(r2.actions[1], OpenUrlAction)
    assert isinstance(r2.actions[2], ScreenshotZoomAction)


def test_parse_fenced_json_and_extra_text() -> None:
    """parse_model_reply extracts JSON from markdown fences or surrounding prose."""
    fenced = """Sure! Here is the next step:
    ```json
    {
      "thought": "Task is complete.",
      "status": "done",
      "message": "Saved the document.",
      "actions": []
    }
    ```
    Hope that helps!"""
    reply = parse_model_reply(fenced)
    assert reply.status == "done"
    assert reply.message == "Saved the document."

    prose = (
        'Thinking aloud: {"thought": "Move {cur} to target.", "status": "continue", '
        '"actions": [{"type": "move", "x": 100, "y": 200}]} end of response.'
    )
    reply2 = parse_model_reply(prose)
    assert reply2.status == "continue"
    assert reply2.actions[0].type == "move"


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "No json here at all.",
        '{"thought": "broken", "status": "continue", "actions": [',
        '{"thought": "missing msg", "status": "done", "actions": []}',
        (
            '{"thought": "too many", "status": "continue", "actions": ['
            '{"type": "wait", "seconds": 1}, {"type": "wait", "seconds": 1}, '
            '{"type": "wait", "seconds": 1}, {"type": "wait", "seconds": 1}]}'
        ),
        (
            '{"thought": "oob", "status": "continue", '
            '"actions": [{"type": "click", "x": 1500, "y": 10}]}'
        ),
    ],
)
def test_parse_malformed_or_invalid_raises(bad_input: str) -> None:
    """Malformed JSON or schema violations raise ModelReplyParseError."""
    with pytest.raises(ModelReplyParseError):
        parse_model_reply(bad_input)
