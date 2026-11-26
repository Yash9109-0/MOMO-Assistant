"""LLM provider abstractions: OpenRouter, local Ollama, and generic OpenAI-compatible."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from screenpilot.config import CustomProviderSettings, OllamaSettings, OpenRouterSettings
from screenpilot.llm.openrouter_client import (
    OpenRouterClient,
    OpenRouterError,
    OpenRouterResponseError,
    OpenRouterServerError,
    OpenRouterTimeoutError,
)

OLLAMA_SETUP_HINT = (
    "Ollama is not running or has no vision model installed. "
    "Install Ollama (https://ollama.com) and run:\n"
    "  ollama pull gemma3:4b\n"
    "  ollama pull qwen2.5vl:7b"
)

_VISION_FAMILIES: tuple[str, ...] = (
    "llava",
    "qwen2.5vl",
    "qwen2-vl",
    "qwen2_vl",
    "gemma3",
    "gemma4",
    "llama3.2-vision",
    "minicpm-v",
    "moondream",
    "bakllava",
    "granite3.2-vision",
    "mistral-small3.1",
)


@dataclass(slots=True, frozen=True)
class OllamaModelInfo:
    """Metadata for an installed local Ollama model."""

    name: str
    supports_vision: bool


class LLMProvider(Protocol):
    """Protocol implemented by all vision/text LLM providers."""

    @property
    def name(self) -> str: ...

    @property
    def is_local(self) -> bool: ...

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 800,
        response_format: dict[str, Any] | None = None,
    ) -> str: ...

    async def aclose(self) -> None: ...


class OpenRouterProvider:
    """OpenRouter cloud provider wrapping `OpenRouterClient`."""

    def __init__(
        self,
        settings: OpenRouterSettings,
        client: OpenRouterClient | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = client or OpenRouterClient(settings, transport=transport)

    @property
    def name(self) -> str:
        return "openrouter"

    @property
    def is_local(self) -> bool:
        return False

    @property
    def client(self) -> OpenRouterClient:
        return self._client

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 800,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        return await self._client.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


class OllamaProvider:
    """Local unlimited LLM provider using Ollama's OpenAI-compatible API."""

    def __init__(
        self,
        settings: OllamaSettings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings or OllamaSettings()
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def is_local(self) -> bool:
        return True

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._settings.base_url.rstrip("/"),
                timeout=httpx.Timeout(self._settings.timeout_s),
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def is_running(self) -> bool:
        """Return `True` if the local Ollama server responds to `GET /api/tags`."""
        try:
            resp = await self._get_client().get("/api/tags", timeout=3.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[OllamaModelInfo]:
        """List installed Ollama models and detect vision capability."""
        try:
            resp = await self._get_client().get("/api/tags", timeout=5.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            return []

        raw_models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(raw_models, list):
            return []

        results: list[OllamaModelInfo] = []
        for item in raw_models:
            if not isinstance(item, dict):
                continue
            model_name = str(item.get("name", "")).strip()
            if not model_name:
                continue
            supports_vision = await self._check_vision_support(model_name, item)
            results.append(OllamaModelInfo(name=model_name, supports_vision=supports_vision))
        return results

    async def _check_vision_support(self, model_name: str, tag_item: dict[str, Any]) -> bool:
        lower = model_name.lower()
        if any(fam in lower for fam in _VISION_FAMILIES):
            return True
        details = tag_item.get("details")
        if isinstance(details, dict):
            families = details.get("families") or []
            if any(
                any(vf in str(f).lower() for vf in _VISION_FAMILIES)
                for f in (families if isinstance(families, list) else [])
            ):
                return True
        try:
            show_resp = await self._get_client().post(
                "/api/show", json={"name": model_name}, timeout=3.0
            )
            if show_resp.status_code == 200:
                show_data = show_resp.json()
                caps = show_data.get("capabilities") if isinstance(show_data, dict) else None
                if isinstance(caps, list) and "vision" in [str(c).lower() for c in caps]:
                    return True
        except Exception:
            pass
        return False

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 800,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self._settings.temperature,
            "max_tokens": min(max_tokens, self._settings.num_predict),
            "keep_alive": self._settings.keep_alive,
            "options": {
                "num_ctx": self._settings.num_ctx,
                "num_predict": self._settings.num_predict,
                "temperature": self._settings.temperature,
            },
        }
        if response_format is not None:
            payload["response_format"] = response_format

        try:
            resp = await self._get_client().post("/v1/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise OpenRouterTimeoutError(
                f"Ollama request for {model!r} timed out after {self._settings.timeout_s}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise OpenRouterServerError(f"Ollama connection error: {exc}") from exc

        if resp.status_code >= 400:
            raise OpenRouterResponseError(
                f"Ollama rejected request for {model!r} (HTTP {resp.status_code}): "
                f"{resp.text[:200]}"
            )
        return _extract_openai_content(resp, model, provider_name="Ollama")


class GenericOpenAICompatibleProvider:
    """Generic OpenAI-compatible provider for Gemini, Groq, Mistral, etc."""

    def __init__(
        self,
        settings: CustomProviderSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport
        self._client: httpx.AsyncClient | None = None

    @property
    def name(self) -> str:
        return self._settings.name

    @property
    def is_local(self) -> bool:
        return False

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._settings.base_url.rstrip("/"),
                timeout=httpx.Timeout(self._settings.timeout_s),
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 800,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        headers = {"Content-Type": "application/json"}
        if self._settings.api_key:
            headers["Authorization"] = f"Bearer {self._settings.api_key}"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        try:
            resp = await self._get_client().post("/chat/completions", headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise OpenRouterTimeoutError(f"{self.name} request timed out.") from exc
        except httpx.HTTPError as exc:
            raise OpenRouterServerError(f"{self.name} network error: {exc}") from exc

        if resp.status_code >= 400:
            raise OpenRouterError(f"{self.name} error (HTTP {resp.status_code}): {resp.text[:200]}")
        return _extract_openai_content(resp, model, provider_name=self.name)


def _extract_openai_content(resp: httpx.Response, model: str, provider_name: str) -> str:
    try:
        data = resp.json()
    except Exception as exc:
        raise OpenRouterResponseError(
            f"Malformed JSON from {provider_name} for {model!r}."
        ) from exc

    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise OpenRouterResponseError(f"{provider_name} returned no choices for {model!r}.")
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise OpenRouterResponseError(f"{provider_name} returned empty content for {model!r}.")
    return content


async def benchmark_ollama_model(
    settings: OllamaSettings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Run 3 synthetic screenshot steps against Ollama and report speed and JSON validity."""
    import time

    from PIL import Image

    from screenpilot.core.schema import ModelReplyParseError, parse_model_reply
    from screenpilot.llm.prompts import build_messages
    from screenpilot.screen.capture import CapturedFrame

    cfg = settings or OllamaSettings()
    provider = OllamaProvider(cfg, transport=transport)
    try:
        if not await provider.is_running():
            return {"ok": False, "error": OLLAMA_SETUP_HINT}
        models = await provider.list_models()
        vision_names = [m.name for m in models if m.supports_vision]
        if not vision_names:
            return {"ok": False, "error": OLLAMA_SETUP_HINT}

        target_model = vision_names[0]
        for pref in cfg.preferred_models:
            for vn in vision_names:
                if vn.lower().startswith(pref.lower().split(":")[0]):
                    target_model = vn
                    break
            else:
                continue
            break

        frame = CapturedFrame(
            image=Image.new("RGB", (cfg.screenshot_max_width, 540), color=(35, 45, 55)),
            original_size=(1920, 1080),
            scaled_size=(cfg.screenshot_max_width, 540),
            monitor_offset=(0, 0),
            scale_factor=1.0,
            timestamp=0.0,
        )
        msgs = build_messages("Open calculator", frame)

        valid_count = 0
        t0 = time.perf_counter()
        for _ in range(3):
            raw = await provider.chat(msgs, model=target_model)
            try:
                parse_model_reply(raw)
                valid_count += 1
            except ModelReplyParseError:
                pass
        elapsed = time.perf_counter() - t0
        return {
            "ok": True,
            "model": target_model,
            "avg_s": elapsed / 3.0,
            "valid_count": valid_count,
            "valid_pct": (valid_count / 3.0) * 100.0,
        }
    finally:
        await provider.aclose()
