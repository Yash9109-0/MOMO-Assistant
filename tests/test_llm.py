"""Unit tests for llm.openrouter_client, llm.model_router, and llm.prompts."""

from __future__ import annotations

import json

import httpx
import pytest
from PIL import Image

from screenpilot.config import OpenRouterSettings
from screenpilot.llm.model_router import ModelRouter, fetch_free_vision_models
from screenpilot.llm.openrouter_client import (
    OpenRouterAuthError,
    OpenRouterClient,
    OpenRouterResponseError,
    OpenRouterTimeoutError,
)
from screenpilot.llm.prompts import build_messages
from screenpilot.screen.capture import CapturedFrame


def _settings(models: list[str] | None = None, max_retries: int = 1) -> OpenRouterSettings:
    return OpenRouterSettings(
        api_key="sk-or-secret-never-log",
        base_url="https://openrouter.ai/api/v1",
        models=models or ["model/a:free", "model/b:free"],
        timeout_s=5.0,
        max_retries=max_retries,
        requests_per_minute=60,
    )


async def _noop_sleep(_: float) -> None:
    return None


async def test_openrouter_client_success() -> None:
    """Client sends Authorization/X-Title headers and returns message content."""
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"status":"done"}'}}]},
        )

    transport = httpx.MockTransport(handler)
    async with OpenRouterClient(_settings(), transport=transport, sleep_fn=_noop_sleep) as client:
        text = await client.chat([{"role": "user", "content": "hi"}], model="model/a:free")

    assert text == '{"status":"done"}'
    assert seen_headers.get("authorization") == "Bearer sk-or-secret-never-log"
    assert seen_headers.get("x-title") == "ScreenPilot"


async def test_router_429_fallback_to_second_model() -> None:
    """ModelRouter cools down rate-limited model and falls back to the next model."""
    called_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        called_models.append(model)
        if model == "model/a:free":
            return httpx.Response(429, headers={"Retry-After": "10"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"status":"continue"}'}}]},
        )

    transport = httpx.MockTransport(handler)
    client = OpenRouterClient(_settings(max_retries=0), transport=transport, sleep_fn=_noop_sleep)
    router = ModelRouter(_settings(max_retries=0), client=client)

    try:
        result = await router.chat([{"role": "user", "content": "step"}])
        assert result == '{"status":"continue"}'
        assert called_models == ["model/a:free", "model/b:free"]
        assert router.last_working_model == "model/b:free"
        assert router.daily_requests == 2
    finally:
        await client.aclose()


async def test_openrouter_401_raises_without_leaking_key() -> None:
    """HTTP 401 raises OpenRouterAuthError immediately and never exposes the API key."""
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": {"message": "Invalid key"}})

    transport = httpx.MockTransport(handler)
    async with OpenRouterClient(
        _settings(max_retries=2), transport=transport, sleep_fn=_noop_sleep
    ) as client:
        with pytest.raises(OpenRouterAuthError) as exc_info:
            await client.chat([{"role": "user", "content": "hi"}], model="model/a:free")

    assert calls == 1
    assert "sk-or-secret-never-log" not in str(exc_info.value)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not-valid-json"),
        httpx.Response(200, json={"error": {"message": "Model overloaded"}}),
        httpx.Response(200, json={"choices": []}),
    ],
)
async def test_openrouter_malformed_or_error_body(response: httpx.Response) -> None:
    """Malformed JSON, in-body errors, and empty choices raise OpenRouterResponseError."""
    transport = httpx.MockTransport(lambda _: response)
    async with OpenRouterClient(_settings(), transport=transport, sleep_fn=_noop_sleep) as client:
        with pytest.raises(OpenRouterResponseError):
            await client.chat([{"role": "user", "content": "hi"}], model="model/a:free")


async def test_openrouter_timeout_retries_and_raises() -> None:
    """Timeouts retry up to max_retries then raise OpenRouterTimeoutError."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timed out", request=request)

    transport = httpx.MockTransport(handler)
    async with OpenRouterClient(
        _settings(max_retries=2), transport=transport, sleep_fn=_noop_sleep
    ) as client:
        with pytest.raises(OpenRouterTimeoutError):
            await client.chat([{"role": "user", "content": "hi"}], model="model/a:free")

    assert attempts == 3


async def test_fetch_free_vision_models_filters_and_falls_back() -> None:
    """fetch_free_vision_models selects free image models and falls back on failure."""

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "paid/vision",
                        "pricing": {"prompt": "0.001", "completion": "0.002"},
                        "architecture": {"input_modalities": ["text", "image"]},
                    },
                    {
                        "id": "free/text-only:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "architecture": {"input_modalities": ["text"]},
                    },
                    {
                        "id": "free/vision-ok:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "architecture": {"input_modalities": ["text", "image"]},
                    },
                ]
            },
        )

    models = await fetch_free_vision_models(_settings(), transport=httpx.MockTransport(handler))
    assert models == ["free/vision-ok:free"]

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    fallback = await fetch_free_vision_models(
        _settings(models=["fallback/m:free"]),
        transport=httpx.MockTransport(failing_handler),
    )
    assert fallback == ["fallback/m:free"]


def test_build_messages_limits_history_and_attaches_single_image() -> None:
    """build_messages includes system, last 6 history steps, and 1 image_url."""
    frame = CapturedFrame(
        image=Image.new("RGB", (320, 180)),
        original_size=(320, 180),
        scaled_size=(320, 180),
        monitor_offset=(0, 0),
        scale_factor=1.0,
        timestamp=0.0,
    )
    history = [f"step {i}" for i in range(10)]
    messages = build_messages("Open settings", frame, history=history)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    user_parts = messages[1]["content"]
    assert len(user_parts) == 2
    assert user_parts[0]["type"] == "text"
    assert "step 4" in user_parts[0]["text"]
    assert "step 3" not in user_parts[0]["text"]
    assert user_parts[1]["type"] == "image_url"
    assert user_parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
