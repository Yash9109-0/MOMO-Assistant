"""10-task end-to-end verification suite covering voice wake-word -> Agent -> Executor."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest
from PIL import Image

from screenpilot.config import Settings, VoiceSettings
from screenpilot.control.executor import Executor
from screenpilot.core.agent import Agent, AgentCallbacks
from screenpilot.core.planner import Planner
from screenpilot.llm.model_router import ModelRouter
from screenpilot.llm.openrouter_client import OpenRouterClient
from screenpilot.screen.capture import CapturedFrame
from screenpilot.voice.service import VoiceService


class _DummyCapturer:
    def capture_screen(self, monitor_index: int | None = None) -> CapturedFrame:
        _ = monitor_index
        return CapturedFrame(
            image=Image.new("RGB", (640, 360), color=(30, 30, 30)),
            original_size=(1920, 1080),
            scaled_size=(640, 360),
            monitor_offset=(0, 0),
            scale_factor=1.0,
            timestamp=0.0,
        )

    def capture_region(self, box: tuple[int, int, int, int]) -> CapturedFrame:
        _ = box
        return self.capture_screen()


TEN_TASK_CASES: list[tuple[str, str, list[dict[str, object]], str]] = [
    (
        "Hey, Momo, open calculator and compute 12 times 12",
        "open calculator and compute 12 times 12",
        [
            {
                "thought": "Opening calculator.",
                "status": "continue",
                "actions": [{"type": "open_app", "name": "calc"}],
            },
            {
                "thought": "Typing 12*12=.",
                "status": "continue",
                "actions": [{"type": "type", "text": "12*12="}],
            },
            {"thought": "Done.", "status": "done", "message": "12 times 12 is 144.", "actions": []},
        ],
        "12 times 12 is 144.",
    ),
    (
        "Hey moumo, open Spotify and play a song",
        "open Spotify and play a song",
        [
            {
                "thought": "Opening Spotify.",
                "status": "continue",
                "actions": [{"type": "open_app", "name": "spotify"}],
            },
            {
                "thought": "Pressing space to play.",
                "status": "continue",
                "actions": [{"type": "key", "keys": ["space"]}],
            },
            {"thought": "Playing.", "status": "done", "message": "Playing Spotify.", "actions": []},
        ],
        "Playing Spotify.",
    ),
    (
        "Hey Momo, search today's weather",
        "search today's weather",
        [
            {
                "thought": "Opening weather search.",
                "status": "continue",
                "actions": [{"type": "open_url", "url": "https://www.google.com/search?q=weather"}],
            },
            {"thought": "Done.", "status": "done", "message": "Opened weather.", "actions": []},
        ],
        "Opened weather.",
    ),
    (
        "Hey, Momo, open notepad and write hello",
        "open notepad and write hello",
        [
            {
                "thought": "Opening notepad.",
                "status": "continue",
                "actions": [{"type": "open_app", "name": "notepad"}],
            },
            {
                "thought": "Typing hello.",
                "status": "continue",
                "actions": [{"type": "type", "text": "hello"}],
            },
            {"thought": "Done.", "status": "done", "message": "Wrote hello.", "actions": []},
        ],
        "Wrote hello.",
    ),
    (
        "Hey Momo, scroll down",
        "scroll down",
        [
            {
                "thought": "Scrolling down.",
                "status": "continue",
                "actions": [
                    {"type": "scroll", "x": 500, "y": 500, "direction": "down", "amount": 5}
                ],
            },
            {"thought": "Done.", "status": "done", "message": "Scrolled down.", "actions": []},
        ],
        "Scrolled down.",
    ),
    (
        "Hey Momo, move the mouse to center",
        "move the mouse to center",
        [
            {
                "thought": "Moving mouse.",
                "status": "continue",
                "actions": [{"type": "move", "x": 500, "y": 500}],
            },
            {"thought": "Done.", "status": "done", "message": "Moved cursor.", "actions": []},
        ],
        "Moved cursor.",
    ),
    (
        "Hey Momo, drag window",
        "drag window",
        [
            {
                "thought": "Dragging.",
                "status": "continue",
                "actions": [
                    {"type": "drag", "x1": 200, "y1": 100, "x2": 400, "y2": 200, "duration": 0.2}
                ],
            },
            {"thought": "Done.", "status": "done", "message": "Dragged.", "actions": []},
        ],
        "Dragged.",
    ),
    (
        "Hey Momo, zoom into C4 and click",
        "zoom into C4 and click",
        [
            {
                "thought": "Zooming in.",
                "status": "continue",
                "actions": [{"type": "screenshot_zoom", "cell": "C4"}],
            },
            {
                "thought": "Clicking target.",
                "status": "continue",
                "actions": [{"type": "click", "x": 500, "y": 500, "button": "left", "clicks": 1}],
            },
            {"thought": "Done.", "status": "done", "message": "Clicked target.", "actions": []},
        ],
        "Clicked target.",
    ),
    (
        "Hey moumo, are you listening?",
        "are you listening?",
        [
            {
                "thought": "User is checking if I am listening.",
                "status": "done",
                "message": "Yes, I am listening and ready!",
                "actions": [],
            }
        ],
        "Yes, I am listening and ready!",
    ),
    (
        "Hey Momo, copy the selected text",
        "copy the selected text",
        [
            {
                "thought": "Copying selection.",
                "status": "continue",
                "actions": [{"type": "key", "keys": ["ctrl", "c"]}],
            },
            {"thought": "Done.", "status": "done", "message": "Copied text.", "actions": []},
        ],
        "Copied text.",
    ),
]


@pytest.mark.parametrize(
    ("spoken", "expected_goal", "scripted_replies", "expected_result"),
    TEN_TASK_CASES,
)
async def test_ten_voice_tasks_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    spoken: str,
    expected_goal: str,
    scripted_replies: list[dict[str, object]],
    expected_result: str,
) -> None:
    """Each of 10 voice-triggered tasks passes wake-word filter and completes end-to-end."""
    mock_pg = MagicMock()
    monkeypatch.setattr("screenpilot.control.executor.pyautogui", mock_pg)
    monkeypatch.setattr("screenpilot.control.executor.subprocess.Popen", MagicMock())
    monkeypatch.setattr(
        "screenpilot.control.executor.webbrowser.open", MagicMock(return_value=True)
    )
    monkeypatch.setattr("screenpilot.core.agent.get_active_window_title", lambda: "Desktop")

    captured_goals: list[str] = []
    vs = VoiceService(
        VoiceSettings(wake_word="hey momo", continuous_listening=True),
        enable_hotkeys=False,
        on_text=captured_goals.append,
    )
    vs.handle_transcript(spoken, apply_wake=True)
    assert captured_goals == [expected_goal]

    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        payload = json.dumps(scripted_replies[idx])
        idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": payload}}]})

    s = Settings()
    s.openrouter.api_key = "sk-or-test"
    s.openrouter.models = ["fake/vision:free"]
    s.openrouter.max_retries = 0
    s.openrouter.requests_per_minute = 120
    s.agent.step_delay_s = 0.0
    s.agent.save_run_logs = False
    s.agent.confirm_before_task = False
    s.safety.pause_on_sensitive_window = False

    client = OpenRouterClient(s.openrouter, transport=httpx.MockTransport(handler))
    agent = Agent(
        s,
        _DummyCapturer(),
        Planner(ModelRouter(s.openrouter, client=client)),
        Executor(move_duration=0.0, pause_s=0.0),
        callbacks=AgentCallbacks(),
    )
    try:
        result = await agent.run(captured_goals[0])
    finally:
        await client.aclose()

    assert result == expected_result
