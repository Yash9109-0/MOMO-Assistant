"""Async OpenRouter HTTP client built on httpx (OpenAI-compatible chat completions)."""

from __future__ import annotations

import asyncio
import json
import random
from collections.abc import Awaitable, Callable
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
from loguru import logger

from screenpilot.config import OpenRouterSettings


class OpenRouterError(Exception):
    """Base error for OpenRouter client failures."""


class OpenRouterAuthError(OpenRouterError):
    """Raised on HTTP 401 (invalid or missing API key)."""


class OpenRouterPermissionError(OpenRouterError):
    """Raised on HTTP 402/403 (insufficient credits, quota, or permission)."""


class OpenRouterRateLimitError(OpenRouterError):
    """Raised on HTTP 429 rate limits."""

    def __init__(
        self,
        message: str,
        retry_after_s: float | None = None,
        *,
        is_daily_limit: bool = False,
    ) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s
        self.is_daily_limit = is_daily_limit


class OpenRouterZDRError(OpenRouterError):
    """Raised on HTTP 404 due to OpenRouter ZDR / guardrail / data policy settings."""


class OpenRouterModelNotFoundError(OpenRouterError):
    """Raised on HTTP 404 when a model ID does not exist or is no longer served."""


class OpenRouterServerError(OpenRouterError):
    """Raised on HTTP 5xx server errors."""


class OpenRouterTimeoutError(OpenRouterError):
    """Raised when a request times out."""


class OpenRouterResponseError(OpenRouterError):
    """Raised on empty, malformed, or in-body error responses."""


def _parse_retry_after(headers: httpx.Headers) -> float | None:
    """Extract retry delay in seconds from Retry-After or rate-limit reset headers."""
    retry_after = headers.get("retry-after")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            try:
                dt = parsedate_to_datetime(retry_after)
                return max(0.0, dt.timestamp() - asyncio.get_running_loop().time())
            except Exception:
                pass

    reset = headers.get("x-ratelimit-reset")
    if reset:
        try:
            val = float(reset)
            if val > 1_000_000_000_000:
                val /= 1000.0
            if val > 1_000_000_000:
                import time

                return min(300.0, max(0.0, val - time.time()))
            return min(300.0, max(0.0, val))
        except ValueError:
            pass
    return None


class OpenRouterClient:
    """Async OpenAI-compatible client for OpenRouter chat completions."""

    def __init__(
        self,
        settings: OpenRouterSettings,
        *,
        http_referer: str | None = None,
        x_title: str = "ScreenPilot",
        transport: httpx.AsyncBaseTransport | None = None,
        backoff_base_s: float = 0.5,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._settings = settings
        self._http_referer = http_referer
        self._x_title = x_title
        self._transport = transport
        self._backoff_base_s = backoff_base_s
        self._sleep = sleep_fn
        self._client: httpx.AsyncClient | None = None

    def __repr__(self) -> str:
        return f"OpenRouterClient(base_url={self._settings.base_url!r})"

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._settings.base_url.rstrip("/"),
                timeout=httpx.Timeout(self._settings.timeout_s),
                transport=self._transport,
            )
        return self._client

    async def aclose(self) -> None:
        """Close the underlying `httpx.AsyncClient`."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> OpenRouterClient:
        self._get_client()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def _build_headers(self) -> dict[str, str]:
        if not self._settings.api_key or not self._settings.api_key.strip():
            raise OpenRouterAuthError("OPENROUTER_API_KEY is missing. Set it in .env or Settings.")
        headers: dict[str, str] = {
            "Authorization": f"Bearer {self._settings.api_key}",
            "Content-Type": "application/json",
            "X-Title": self._x_title,
        }
        if self._http_referer:
            headers["HTTP-Referer"] = self._http_referer
        return headers

    def _compute_backoff(self, attempt: int, retry_after_s: float | None = None) -> float:
        if retry_after_s is not None:
            return min(retry_after_s, 30.0)
        exp = self._backoff_base_s * (2**attempt)
        jitter = random.uniform(0.0, self._backoff_base_s)
        return min(exp + jitter, 30.0)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 800,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Send a chat completion request and return the assistant message text."""
        headers = self._build_headers()
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        client = self._get_client()
        max_attempts = 1 + self._settings.max_retries
        last_error: OpenRouterError | None = None

        for attempt in range(max_attempts):
            try:
                response = await client.post("/chat/completions", headers=headers, json=payload)
            except httpx.TimeoutException as exc:
                last_error = OpenRouterTimeoutError(
                    f"Request to model {model!r} timed out after {self._settings.timeout_s}s."
                )
                logger.warning(
                    "OpenRouter timeout on attempt {}/{}: {}", attempt + 1, max_attempts, exc
                )
                if attempt + 1 < max_attempts:
                    await self._sleep(self._compute_backoff(attempt))
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                last_error = OpenRouterServerError(f"Network error calling OpenRouter: {exc}")
                logger.warning(
                    "OpenRouter HTTP error on attempt {}/{}: {}", attempt + 1, max_attempts, exc
                )
                if attempt + 1 < max_attempts:
                    await self._sleep(self._compute_backoff(attempt))
                    continue
                raise last_error from exc

            status = response.status_code
            if status == 401:
                raise OpenRouterAuthError("Invalid OpenRouter API key")
            if status in (402, 403):
                raise OpenRouterPermissionError(
                    f"OpenRouter access denied or quota exhausted (HTTP {status})."
                )
            if status == 429:
                retry_after = _parse_retry_after(response.headers)
                detail = _safe_extract_error_message(response)
                is_daily = any(
                    tok in detail.lower()
                    for tok in ("daily", "per day", "free-models-per-day", "per-day")
                )
                raise OpenRouterRateLimitError(
                    f"OpenRouter rate limit exceeded for {model!r} (HTTP 429): {detail}",
                    retry_after_s=retry_after,
                    is_daily_limit=is_daily,
                )
            if status == 404:
                detail = _safe_extract_error_message(response)
                lowered = detail.lower()
                if any(tok in lowered for tok in ("zdr", "guardrail", "data policy")):
                    raise OpenRouterZDRError(
                        f"OpenRouter privacy/ZDR policy blocked {model!r}: {detail}"
                    )
                raise OpenRouterModelNotFoundError(
                    f"OpenRouter model {model!r} not found or unavailable (HTTP 404): {detail}"
                )
            if status >= 500:
                last_error = OpenRouterServerError(
                    f"OpenRouter server error (HTTP {status}) for model {model!r}."
                )
                if attempt + 1 < max_attempts:
                    await self._sleep(self._compute_backoff(attempt))
                    continue
                raise last_error
            if status >= 400:
                detail = _safe_extract_error_message(response)
                raise OpenRouterResponseError(
                    f"OpenRouter rejected request for {model!r} (HTTP {status}): {detail}"
                )

            return _parse_chat_response(response, model)

        assert last_error is not None
        raise last_error


def _safe_extract_error_message(response: httpx.Response) -> str:
    """Safely extract an error message from an HTTP error response."""
    try:
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            msg = data["error"].get("message")
            if msg:
                return str(msg)
    except Exception:
        pass
    return response.text[:200] or "Unknown error"


def _parse_chat_response(response: httpx.Response, model: str) -> str:
    """Parse and validate a 200 OK chat completion JSON payload."""
    try:
        data = response.json()
    except json.JSONDecodeError as exc:
        raise OpenRouterResponseError(
            f"Malformed JSON in OpenRouter response for {model!r}."
        ) from exc

    if not isinstance(data, dict):
        raise OpenRouterResponseError(f"Unexpected response type from {model!r}.")

    if "error" in data and data["error"]:
        err = data["error"]
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        raise OpenRouterResponseError(f"OpenRouter returned error for {model!r}: {msg}")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise OpenRouterResponseError(f"OpenRouter response for {model!r} contained no choices.")

    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise OpenRouterResponseError(f"OpenRouter response for {model!r} had empty content.")

    return content
