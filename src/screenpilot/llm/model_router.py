"""Multi-provider model router with smart cooldowns, Ollama discovery, and rate limiting."""

from __future__ import annotations

import asyncio
import datetime
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from loguru import logger

from screenpilot.config import (
    DEFAULT_FREE_VISION_MODELS,
    CustomProviderSettings,
    OllamaSettings,
    OpenRouterSettings,
)
from screenpilot.llm.openrouter_client import (
    OpenRouterAuthError,
    OpenRouterClient,
    OpenRouterError,
    OpenRouterModelNotFoundError,
    OpenRouterRateLimitError,
    OpenRouterZDRError,
)
from screenpilot.llm.providers import (
    OLLAMA_SETUP_HINT,
    GenericOpenAICompatibleProvider,
    LLMProvider,
    OllamaProvider,
    OpenRouterProvider,
)

ZDR_NOTICE = (
    "OpenRouter privacy settings block free models. "
    "Open https://openrouter.ai/settings/privacy, disable Zero Data Retention "
    "and allow free endpoints, or use a local Ollama model."
)


@dataclass(slots=True, frozen=True)
class RouteEntry:
    """A `(provider_name, model_id)` pair in the routing table."""

    provider: str
    model: str


class AllModelsFailedError(OpenRouterError):
    """Raised when every configured vision model fails or is in cooldown."""

    def __init__(
        self,
        message: str,
        *,
        details: str = "",
        earliest_recovery_s: float = 20.0,
    ) -> None:
        super().__init__(message)
        self.details = details or message
        self.earliest_recovery_s = max(1.0, earliest_recovery_s)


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


def _order_openrouter_models(models: list[str]) -> list[str]:
    """Place `openrouter/free` meta-router at the very end of the list."""
    regular = [m for m in models if m != "openrouter/free"]
    if "openrouter/free" in models:
        regular.append("openrouter/free")
    return regular


class ModelRouter:
    """Routes chat requests across `(provider, model)` entries with smart failover."""

    def __init__(
        self,
        settings: OpenRouterSettings,
        client: OpenRouterClient | None = None,
        *,
        ollama_settings: OllamaSettings | None = None,
        ollama_provider: OllamaProvider | None = None,
        custom_providers: list[CustomProviderSettings] | None = None,
        routes: list[RouteEntry] | None = None,
        default_cooldown_s: float = 20.0,
        clock: Callable[[], float] = time.monotonic,
        on_zdr_notice: Callable[[str], None] | None = None,
        on_ollama_hint: Callable[[str], None] | None = None,
    ) -> None:
        self._settings = settings
        self._client = client or OpenRouterClient(settings)
        self._ollama_settings = ollama_settings
        self._default_cooldown_s = default_cooldown_s
        self._clock = clock
        self._on_zdr_notice = on_zdr_notice
        self._on_ollama_hint = on_ollama_hint
        self._zdr_notified = False
        self._initialized = False

        self._providers: dict[str, LLMProvider] = {
            "openrouter": OpenRouterProvider(settings, client=self._client)
        }
        if ollama_provider is not None:
            self._providers["ollama"] = ollama_provider
        elif ollama_settings is not None and ollama_settings.enabled:
            self._providers["ollama"] = OllamaProvider(ollama_settings)

        for cp in custom_providers or []:
            self._providers[cp.name] = GenericOpenAICompatibleProvider(cp)

        if routes is not None:
            self._routes: list[RouteEntry] = list(routes)
        else:
            or_models = _order_openrouter_models(
                list(settings.models) or list(DEFAULT_FREE_VISION_MODELS)
            )
            self._routes = [RouteEntry("openrouter", m) for m in or_models]
            for cp in custom_providers or []:
                for m in cp.models:
                    self._routes.append(RouteEntry(cp.name, m))

        self._cooldown_until: dict[tuple[str, str], float] = {}
        self._consecutive_429: dict[tuple[str, str], int] = {}
        self._session_disabled: set[tuple[str, str]] = set()
        self.last_working_route: RouteEntry | None = None
        self._bucket = TokenBucket(settings.requests_per_minute, clock=clock)
        self._daily_count = 0
        self._daily_date = datetime.date.today()

    @property
    def last_working_model(self) -> str | None:
        """Model ID of the most recent successful route."""
        return self.last_working_route.model if self.last_working_route else None

    @property
    def last_working_is_local(self) -> bool:
        """Whether the most recent successful route used a local provider (e.g. Ollama)."""
        if self.last_working_route is None:
            return False
        prov = self._providers.get(self.last_working_route.provider)
        return prov.is_local if prov else False

    @property
    def daily_requests(self) -> int:
        """Number of cloud requests made today (resets on date rollover)."""
        today = datetime.date.today()
        if today != self._daily_date:
            self._daily_date = today
            self._daily_count = 0
        return self._daily_count

    def _increment_daily(self) -> None:
        _ = self.daily_requests
        self._daily_count += 1

    def _ordered_candidates(self) -> list[RouteEntry]:
        now = self._clock()
        ordered: list[RouteEntry] = []
        if self.last_working_route and self.last_working_route in self._routes:
            ordered.append(self.last_working_route)
        for route in self._routes:
            if route not in ordered:
                ordered.append(route)
        return [
            r
            for r in ordered
            if (r.provider, r.model) not in self._session_disabled
            and self._cooldown_until.get((r.provider, r.model), 0.0) <= now
        ]

    def _earliest_recovery_seconds(self) -> float:
        now = self._clock()
        waits = [
            max(1.0, until - now)
            for key, until in self._cooldown_until.items()
            if key not in self._session_disabled and until > now
        ]
        return min(waits) if waits else self._default_cooldown_s

    def mark_cooldown(
        self, model: str, seconds: float | None = None, provider: str = "openrouter"
    ) -> None:
        """Put `(provider, model)` into cooldown for `seconds`."""
        duration = seconds if seconds is not None else self._default_cooldown_s
        self._cooldown_until[(provider, model)] = self._clock() + max(1.0, duration)

    async def initialize(self) -> None:
        """Discover local Ollama vision models and prune invalid OpenRouter IDs at startup."""
        if self._initialized:
            return
        self._initialized = True
        await self._discover_ollama_models()
        await self.sync_openrouter_models()

    async def _discover_ollama_models(self) -> None:
        ollama = self._providers.get("ollama")
        if not isinstance(ollama, OllamaProvider):
            return
        if not await ollama.is_running():
            if self._on_ollama_hint is not None:
                self._on_ollama_hint(OLLAMA_SETUP_HINT)
            return
        installed = await ollama.list_models()
        vision_models = [m.name for m in installed if m.supports_vision]
        if not vision_models:
            if self._on_ollama_hint is not None:
                self._on_ollama_hint(OLLAMA_SETUP_HINT)
            return
        preferred = (
            self._ollama_settings.preferred_models
            if self._ollama_settings is not None
            else ["qwen2.5vl:3b", "gemma3:4b"]
        )

        def _rank(name: str) -> tuple[int, str]:
            lower = name.lower()
            for idx, pref in enumerate(preferred):
                if lower == pref.lower() or lower.startswith(pref.lower().split(":")[0]):
                    return (idx, lower)
            return (len(preferred), lower)

        vision_models.sort(key=_rank)
        existing_ollama = {r.model for r in self._routes if r.provider == "ollama"}
        new_routes = [RouteEntry("ollama", m) for m in vision_models if m not in existing_ollama]
        if new_routes:
            self._routes = new_routes + self._routes

    async def sync_openrouter_models(self) -> None:
        """Fetch live OpenRouter free vision models, prune dead IDs, put openrouter/free last."""
        if not self._settings.api_key:
            return
        live = await fetch_free_vision_models(
            self._settings, transport=self._client._transport, return_empty_on_fail=True
        )
        if not live:
            return
        live_set = set(live)
        live_set.add("openrouter/free")

        kept_or: list[str] = []
        for r in self._routes:
            if r.provider == "openrouter":
                if r.model in live_set:
                    kept_or.append(r.model)
                else:
                    logger.info("Pruned unavailable OpenRouter model: {}", r.model)

        ordered_or = _order_openrouter_models(kept_or or live)
        non_or = [r for r in self._routes if r.provider != "openrouter"]
        self._routes = non_or + [RouteEntry("openrouter", m) for m in ordered_or]

    async def _discover_more_openrouter_models(
        self, tried: set[tuple[str, str]]
    ) -> list[RouteEntry]:
        discovered = await fetch_free_vision_models(
            self._settings, transport=self._client._transport
        )
        now = self._clock()
        added: list[RouteEntry] = []
        for m in _order_openrouter_models(discovered):
            entry = RouteEntry("openrouter", m)
            if entry not in self._routes:
                self._routes.append(entry)
            key = ("openrouter", m)
            if (
                key not in tried
                and key not in self._session_disabled
                and self._cooldown_until.get(key, 0.0) <= now
            ):
                added.append(entry)
        return added

    async def chat(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 800,
        response_format: dict[str, Any] | None = None,
        *,
        prefer_cloud: bool = False,
    ) -> str:
        """Send a chat request, failing over across `(provider, model)` routes."""
        errors: list[str] = []
        tried: set[tuple[str, str]] = set()

        for attempt_round in range(2):
            candidates = [
                r
                for r in self._ordered_candidates()
                if (r.provider, r.model) not in tried
                and not (prefer_cloud and r.provider == "ollama")
            ]
            if not candidates and attempt_round == 0:
                candidates = await self._discover_more_openrouter_models(tried)
            if not candidates:
                break

            for route in candidates:
                key = (route.provider, route.model)
                tried.add(key)
                provider = self._providers.get(route.provider)
                if provider is None:
                    continue

                if not provider.is_local:
                    await self._bucket.acquire()
                    self._increment_daily()

                try:
                    text = await provider.chat(
                        messages=messages,
                        model=route.model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                    )
                    self._consecutive_429[key] = 0
                    self.last_working_route = route
                    return text
                except OpenRouterAuthError:
                    raise
                except OpenRouterZDRError as exc:
                    self._session_disabled.add(key)
                    logger.warning("ZDR blocked {}/{}: {}", route.provider, route.model, exc)
                    errors.append(f"{route.provider}/{route.model}: ZDR privacy policy")
                    if not self._zdr_notified:
                        self._zdr_notified = True
                        if self._on_zdr_notice is not None:
                            self._on_zdr_notice(ZDR_NOTICE)
                except OpenRouterModelNotFoundError as exc:
                    if route in self._routes:
                        self._routes.remove(route)
                    logger.info(
                        "Removed unavailable model {}/{}: {}", route.provider, route.model, exc
                    )
                    errors.append(f"{route.provider}/{route.model}: model not found")
                except OpenRouterRateLimitError as exc:
                    count = self._consecutive_429.get(key, 0) + 1
                    self._consecutive_429[key] = count
                    if exc.is_daily_limit:
                        cooldown = exc.retry_after_s or 3600.0
                    elif exc.retry_after_s is not None:
                        cooldown = exc.retry_after_s
                    else:
                        cooldown = min(300.0, self._default_cooldown_s * (2 ** (count - 1)))
                    self.mark_cooldown(route.model, cooldown, provider=route.provider)
                    logger.warning(
                        "{}/{} rate-limited; cooling down for {:.1f}s",
                        route.provider,
                        route.model,
                        cooldown,
                    )
                    errors.append(f"{route.provider}/{route.model}: rate limited ({cooldown:.0f}s)")
                except OpenRouterError as exc:
                    self.mark_cooldown(
                        route.model, self._default_cooldown_s, provider=route.provider
                    )
                    logger.warning(
                        "{}/{} failed ({}); trying next", route.provider, route.model, exc
                    )
                    errors.append(f"{route.provider}/{route.model}: {exc}")

            if attempt_round == 0:
                extra = await self._discover_more_openrouter_models(tried)
                if not extra:
                    break

        recovery_s = self._earliest_recovery_seconds()
        summary = (
            "All AI models are temporarily busy or unavailable.\n"
            f"Retrying automatically in ~{round(recovery_s)}s."
        )
        raise AllModelsFailedError(
            summary,
            details="; ".join(errors) if errors else summary,
            earliest_recovery_s=recovery_s,
        )


def _is_zero_price(value: Any) -> bool:
    if value is None:
        return False
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _supports_images(model_obj: dict[str, Any]) -> bool:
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
    return_empty_on_fail: bool = False,
) -> list[str]:
    """Fetch free vision-capable model IDs from OpenRouter's `/models` endpoint."""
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
        return [] if return_empty_on_fail else fallback

    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        return [] if return_empty_on_fail else fallback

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
        if is_free and _supports_images(item) and "lyria" not in model_id.lower():
            found.append(model_id)

    if not found:
        return [] if return_empty_on_fail else fallback
    return _order_openrouter_models(found)
