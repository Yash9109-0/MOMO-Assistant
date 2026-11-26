"""Unit tests for llm.openrouter_client, llm.model_router, and llm.prompts."""

from __future__ import annotations

import json

import httpx
import pytest
from PIL import Image

from screenpilot.config import OllamaSettings, OpenRouterSettings
from screenpilot.core.planner import Planner
from screenpilot.llm.intent import classify_intent
from screenpilot.llm.model_router import (
    ZDR_NOTICE,
    AllModelsFailedError,
    ModelRouter,
    RouteEntry,
    fetch_free_vision_models,
)
from screenpilot.llm.openrouter_client import (
    OpenRouterAuthError,
    OpenRouterClient,
    OpenRouterResponseError,
    OpenRouterTimeoutError,
    _parse_retry_after,
)
from screenpilot.llm.prompts import build_messages
from screenpilot.llm.providers import OllamaProvider, benchmark_ollama_model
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


def test_parse_retry_after_milliseconds_header() -> None:
    """Millisecond X-RateLimit-Reset headers are converted to seconds and capped."""
    import time

    future_ms = str(int((time.time() + 12.0) * 1000))
    delay = _parse_retry_after(httpx.Headers({"x-ratelimit-reset": future_ms}))
    assert delay is not None
    assert 0.0 <= delay <= 30.0


async def test_router_auto_discovers_more_free_models_on_exhaustion() -> None:
    """When configured models all 429, ModelRouter fetches /models and tries discovered ones."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "model/c:free",
                            "pricing": {"prompt": "0", "completion": "0"},
                            "architecture": {"input_modalities": ["text", "image"]},
                        }
                    ]
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        if body["model"] != "model/c:free":
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": "recovered"}}]})

    transport = httpx.MockTransport(handler)
    cfg = _settings(models=["model/a:free", "model/b:free"], max_retries=0)
    client = OpenRouterClient(cfg, transport=transport, sleep_fn=_noop_sleep)
    router = ModelRouter(cfg, client=client)
    try:
        out = await router.chat([{"role": "user", "content": "hi"}])
        assert out == "recovered"
        assert router.last_working_model == "model/c:free"
    finally:
        await client.aclose()


async def test_router_daily_limit_and_zdr_404_handling() -> None:
    """Daily 429 cools down long; ZDR 404 disables model for session and fires notice once."""
    notices: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        body = json.loads(request.content.decode("utf-8"))
        m = body["model"]
        if m == "zdr/model:free":
            return httpx.Response(
                404,
                json={"error": {"message": "ZDR violation (account settings)"}},
            )
        if m == "daily/model:free":
            return httpx.Response(
                429,
                json={"error": {"message": "free-models-per-day limit exceeded"}},
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    transport = httpx.MockTransport(handler)
    cfg = _settings(models=["zdr/model:free", "daily/model:free", "ok/model:free"], max_retries=0)
    client = OpenRouterClient(cfg, transport=transport, sleep_fn=_noop_sleep)
    router = ModelRouter(cfg, client=client, on_zdr_notice=notices.append)
    try:
        assert await router.chat([{"role": "user", "content": "hi"}]) == "ok"
        assert notices == [ZDR_NOTICE]
        assert ("openrouter", "zdr/model:free") in router._session_disabled
        assert router._cooldown_until[("openrouter", "daily/model:free")] > 1000.0
    finally:
        await client.aclose()


async def test_router_fallback_to_ollama_and_ollama_not_running() -> None:
    """OpenRouter 429 falls back to local Ollama; Ollama not running degrades gracefully."""

    def or_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "15"})

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "gemma3:4b"}]})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "local ollama reply"}}]}
        )

    or_client = OpenRouterClient(
        _settings(models=["or/m:free"], max_retries=0),
        transport=httpx.MockTransport(or_handler),
        sleep_fn=_noop_sleep,
    )
    ollama = OllamaProvider(OllamaSettings(), transport=httpx.MockTransport(ollama_handler))
    router = ModelRouter(
        _settings(models=["or/m:free"], max_retries=0),
        client=or_client,
        ollama_provider=ollama,
        routes=[RouteEntry("openrouter", "or/m:free"), RouteEntry("ollama", "gemma3:4b")],
    )
    try:
        out = await router.chat([{"role": "user", "content": "hi"}])
        assert out == "local ollama reply"
        assert router.last_working_is_local is True
    finally:
        await or_client.aclose()
        await ollama.aclose()

    offline_ollama = OllamaProvider(
        OllamaSettings(),
        transport=httpx.MockTransport(
            lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused", request=req))
        ),
    )
    assert await offline_ollama.is_running() is False
    assert await offline_ollama.list_models() == []
    await offline_ollama.aclose()


async def test_router_all_down_then_auto_recovery() -> None:
    """All providers down raises AllModelsFailedError with recovery time, then recovers."""
    now = 1000.0
    fail = True

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        if fail:
            return httpx.Response(429, headers={"Retry-After": "10"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "back online"}}]})

    cfg = _settings(models=["m/a:free"], max_retries=0)
    client = OpenRouterClient(cfg, transport=httpx.MockTransport(handler), sleep_fn=_noop_sleep)
    router = ModelRouter(cfg, client=client, clock=lambda: now)
    try:
        with pytest.raises(AllModelsFailedError) as exc_info:
            await router.chat([{"role": "user", "content": "hi"}])
        assert exc_info.value.earliest_recovery_s == pytest.approx(10.0, abs=1.0)

        fail = False
        now = 1011.0
        assert await router.chat([{"role": "user", "content": "hi"}]) == "back online"
    finally:
        await client.aclose()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hi", "chat"),
        ("are you free?", "chat"),
        ("what can you do?", "chat"),
        ("thanks!", "chat"),
        ("open calculator and compute 12 times 12", "task"),
        ("click the save button", "task"),
        ("play spotify", "task"),
    ],
)
def test_intent_classifier_cases(text: str, expected: str) -> None:
    """Rule-based intent classifier separates casual chat from desktop tasks."""
    assert classify_intent(text) == expected


async def test_local_escalation_on_invalid_json_and_benchmark() -> None:
    """Invalid JSON from local Ollama escalates that single step to OpenRouter."""

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5vl:3b"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})

    def or_handler(_req: httpx.Request) -> httpx.Response:
        valid = json.dumps(
            {
                "thought": "Cloud fallback.",
                "status": "done",
                "message": "Done via cloud.",
                "actions": [],
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": valid}}]})

    ollama = OllamaProvider(OllamaSettings(), transport=httpx.MockTransport(ollama_handler))
    or_client = OpenRouterClient(
        _settings(models=["or/m:free"], max_retries=0),
        transport=httpx.MockTransport(or_handler),
        sleep_fn=_noop_sleep,
    )
    router = ModelRouter(
        _settings(models=["or/m:free"], max_retries=0),
        client=or_client,
        ollama_provider=ollama,
        routes=[RouteEntry("ollama", "qwen2.5vl:3b"), RouteEntry("openrouter", "or/m:free")],
    )
    planner = Planner(router)
    frame = CapturedFrame(
        image=Image.new("RGB", (320, 180)),
        original_size=(320, 180),
        scaled_size=(320, 180),
        monitor_offset=(0, 0),
        scale_factor=1.0,
        timestamp=0.0,
    )
    try:
        reply = await planner.plan("Test", frame, [])
        assert reply.status == "done"
        assert reply.message == "Done via cloud."
    finally:
        await or_client.aclose()
        await ollama.aclose()

    bench = await benchmark_ollama_model(
        OllamaSettings(),
        transport=httpx.MockTransport(ollama_handler),
    )
    assert bench["ok"] is True
    assert bench["model"] == "qwen2.5vl:3b"
    assert bench["valid_count"] == 0
