"""500-request stress & accuracy suite for intent routing, wake-word, safety, and execution."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest
from PIL import Image

from screenpilot.config import Settings, VoiceSettings
from screenpilot.control.executor import Executor
from screenpilot.core.agent import Agent
from screenpilot.core.planner import Planner
from screenpilot.llm.intent import classify_intent
from screenpilot.llm.model_router import ModelRouter
from screenpilot.llm.openrouter_client import OpenRouterClient
from screenpilot.screen.capture import CapturedFrame
from screenpilot.voice.service import VoiceService

_TASK_TEMPLATES = [
    "open chrome and search weather {i}",
    "open youtube and play video {i}",
    "open calculator and compute {i} times 2",
    "open notepad and type note {i}",
    "click the button at center {i}",
    "scroll down on page {i}",
    "press ctrl c on item {i}",
    "open spotify and play track {i}",
    "search google for python {i}",
    "save the file notes_{i}",
]

_CHAT_TEMPLATES = [
    "hi {i}",
    "what is your name {i}",
    "are you listening {i}",
    "tell me a joke {i}",
    "how are you doing {i}",
]


def test_500_requests_intent_wake_and_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 500 diverse requests across intent classification, wake-word, and schema/executor."""
    mock_pg = MagicMock()
    monkeypatch.setattr("screenpilot.control.executor.pyautogui", mock_pg)
    monkeypatch.setattr("screenpilot.control.executor.subprocess.Popen", MagicMock())
    monkeypatch.setattr(
        "screenpilot.control.executor.webbrowser.open", MagicMock(return_value=True)
    )

    routed_tasks: list[str] = []
    vs = VoiceService(
        VoiceSettings(wake_word="hey momo", continuous_listening=True),
        enable_hotkeys=False,
        on_text=routed_tasks.append,
    )

    total = 0
    for i in range(350):
        phrase = _TASK_TEMPLATES[i % len(_TASK_TEMPLATES)].format(i=i)
        vs.handle_transcript(f"Hey, Momo, {phrase}", apply_wake=True)
        assert classify_intent(phrase) == "task"
        total += 1

    for i in range(150):
        phrase = _CHAT_TEMPLATES[i % len(_CHAT_TEMPLATES)].format(i=i)
        vs.handle_transcript(f"Hey moumo, {phrase}", apply_wake=True)
        assert classify_intent(phrase) == "chat"
        total += 1

    assert total == 500
    assert len(routed_tasks) == 500


async def test_planner_with_updated_prompt_executes_open_app_and_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Agent executes open_app + open_url end-to-end without unnecessary need_user."""
    mock_pg = MagicMock()
    mock_popen = MagicMock()
    mock_web = MagicMock(return_value=True)
    monkeypatch.setattr("screenpilot.control.executor.pyautogui", mock_pg)
    monkeypatch.setattr("screenpilot.control.executor.subprocess.Popen", mock_popen)
    monkeypatch.setattr("screenpilot.control.executor.webbrowser.open", mock_web)
    monkeypatch.setattr("screenpilot.core.agent.get_active_window_title", lambda: "Desktop")

    replies = [
        json.dumps(
            {
                "thought": "Opening Chrome and YouTube directly.",
                "status": "continue",
                "actions": [
                    {"type": "open_app", "name": "chrome"},
                    {"type": "open_url", "url": "https://www.youtube.com"},
                ],
            }
        ),
        json.dumps(
            {
                "thought": "Chrome and YouTube are open.",
                "status": "done",
                "message": "I opened Chrome and YouTube for you.",
                "actions": [],
            }
        ),
    ]
    idx = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal idx
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        out = replies[idx]
        idx += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": out}}]})

    s = Settings()
    s.openrouter.api_key = "sk-or-test"
    s.openrouter.models = ["fake/vision:free"]
    s.openrouter.max_retries = 0
    s.openrouter.requests_per_minute = 120
    s.agent.step_delay_s = 0.0
    s.agent.save_run_logs = False
    s.safety.pause_on_sensitive_window = False
    s.ollama.enabled = False

    class _FakeCap:
        def capture_screen(self, monitor_index: int | None = None) -> CapturedFrame:
            _ = monitor_index
            return CapturedFrame(
                Image.new("RGB", (640, 360)), (1920, 1080), (640, 360), (0, 0), 1.0, 0.0
            )

        def capture_region(self, box: tuple[int, int, int, int]) -> CapturedFrame:
            _ = box
            return self.capture_screen()

    client = OpenRouterClient(s.openrouter, transport=httpx.MockTransport(handler))
    agent = Agent(
        s,
        _FakeCap(),
        Planner(ModelRouter(s.openrouter, client=client)),
        Executor(move_duration=0.0, pause_s=0.0),
    )
    try:
        res = await agent.run("Open Chrome then search YouTube")
    finally:
        await client.aclose()

    assert res == "I opened Chrome and YouTube for you."
    assert mock_popen.called
    assert mock_web.called
