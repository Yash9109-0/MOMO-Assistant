"""Free-model router with cooldowns, token-bucket rate limiting, and model discovery."""

from __future__ import annotations

import asyncio
import datetime
import time
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from loguru import logger

from screenpilot.config import DEFAULT_FREE_VISION_MODELS, OpenRouterSettings
from screenpilot.llm.openrouter_client import (
    OpenRouterAuthError,
    OpenRouterClient,
    OpenRouterError,
    OpenRouterRateLimitError,
)


class AllModelsFailedError(OpenRouterError):
    """Raised when every configured vision model fails or is in cooldown."""


class TokenBucket:
    """Async token-bucket rate limiter enforcing requests-per-minute."""

    def __init__(
        self,
        requests_per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.capacity = float(max(1, requests_per_minute))
        self.refill_rate = self.capacity / 60.0
        self._tokens = self.capacity
        self._clock = clock
        self._sleep = sleep_fn
        self._last_refill = self._clock()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until at least 1 request token is available, then consume it."""
        async with self._lock:
            while True:
                now = self._clock()
                elapsed = max(0.0, now - self._last_refill)
                self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
                self._last_refill = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_s = (1.0 - self._tokens) / self.refill_rate
                await self._sleep(wait_s)


class ModelRouter:
    """Routes vision chat requests across ordered free OpenRouter models with failover."""

    def __init__(
        self,
        settings: OpenRouterSettings,
        client: OpenRouterClient | None = None,
        *,
        default_cooldown_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._client = client or OpenRouterClient(settings)
        self._default_cooldown_s = default_cooldown_s
        self._clock = clock
        self._models: list[str] = list(settings.models) or list(DEFAULT_FREE_VISION_MODELS)
        self._cooldown_until: dict[str, float] = {}
        self.last_working_model: str | None = None
        self._bucket = TokenBucket(settings.requests_per_minute, clock=clock)
        self._daily_count = 0
        self._daily_date = datetime.date.today()

    @property
    def daily_requests(self) -> int:
        """Number of requests made today (resets on date rollover)."""
        today = datetime.date.today()
        if today != self._daily_date:
            self._daily_date = today
            self._daily_count = 0
        return self._daily_count

    def _increment_daily(self) -> None:
        _ = self.daily_requests
        self._daily_count += 1

    def _ordered_candidates(self) -> list[str]:
        """Return candidate models with `last_working_model` first, skipping cooled-down ones."""
        now = self._clock()
        ordered: list[str] = []
        if self.last_working_model and self.last_working_model in self._models:
            ordered.append(self.last_working_model)
        for model in self._models:
            if model not in ordered:
                ordered.append(model)
        return [m for m in ordered if self._cooldown_until.get(m, 0.0) <= now]

    def mark_cooldown(self, model: str, seconds: float | None = None) -> None:
        """Put `model` into cooldown for `seconds`."""
        duration = seconds if seconds is not None else self._default_cooldown_s
        self._cooldown_until[model] = self._clock() + max(1.0, duration)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 800,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Send a vision chat request, failing over across configured free models."""
        candidates = self._ordered_candidates()
        if not candidates:
            raise AllModelsFailedError(
                "All configured vision models are currently in cooldown. Please wait and retry."
            )

        errors: list[str] = []
        for model in candidates:
            await self._bucket.acquire()
            self._increment_daily()
            try:
                text = await self._client.chat(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                )
                self.last_working_model = model
                return text
            except OpenRouterAuthError:
                raise
            except OpenRouterRateLimitError as exc:
                cooldown = exc.retry_after_s or self._default_cooldown_s
                self.mark_cooldown(model, cooldown)
                logger.warning("Model {} rate-limited; cooling down for {:.1f}s", model, cooldown)
                errors.append(f"{model}: {exc}")
            except OpenRouterError as exc:
                self.mark_cooldown(model, self._default_cooldown_s)
                logger.warning("Model {} failed ({}); trying next model", model, exc)
                errors.append(f"{model}: {exc}")

        raise AllModelsFailedError(f"All free vision models failed: {'; '.join(errors)}")


def _is_zero_price(value: Any) -> bool:
    """Return True if a pricing field represents free (0)."""
    if value is None:
        return False
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _supports_images(model_obj: dict[str, Any]) -> bool:
    """Check whether an OpenRouter model metadata entry accepts image inputs."""
    arch = model_obj.get("architecture")
    modalities = None
    if isinstance(arch, dict):
        modalities = arch.get("input_modalities")
    if modalities is None:
        modalities = model_obj.get("input_modalities")
    if isinstance(modalities, list):
        return "image" in [str(m).lower() for m in modalities]
    return False


async def fetch_free_vision_models(
    settings: OpenRouterSettings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[str]:
    """Fetch free vision-capable model IDs from OpenRouter's `/models` endpoint.

    Falls back to `settings.models` (or `DEFAULT_FREE_VISION_MODELS`) on any error.
    """
    cfg = settings or OpenRouterSettings()
    fallback = list(cfg.models) if cfg.models else list(DEFAULT_FREE_VISION_MODELS)

    try:
        async with httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"),
            timeout=httpx.Timeout(cfg.timeout_s),
            transport=transport,
        ) as client:
            resp = await client.get("/models")
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:
        logger.warning("Failed to fetch OpenRouter models ({}); using configured fallback.", exc)
        return fallback

    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return fallback

    found: list[str] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        pricing = item.get("pricing") or {}
        if not isinstance(model_id, str) or not isinstance(pricing, dict):
            continue
        is_free = _is_zero_price(pricing.get("prompt")) and _is_zero_price(
            pricing.get("completion")
        )
        if is_free and _supports_images(item):
            found.append(model_id)

    return found or fallback
