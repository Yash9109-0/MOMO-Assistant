"""Strict Pydantic v2 schemas and parser for vision-model action replies."""

from __future__ import annotations

import json
import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError, model_validator


class ClickAction(BaseModel):
    """Click at normalized `(x, y)` coordinates."""

    type: Literal["click"]
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    button: Literal["left", "right", "middle"] = "left"
    clicks: Literal[1, 2, 3] = 1


class MoveAction(BaseModel):
    """Move the mouse cursor to normalized `(x, y)` coordinates."""

    type: Literal["move"]
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)


class DragAction(BaseModel):
    """Drag from `(x1, y1)` to `(x2, y2)` in normalized coordinates."""

    type: Literal["drag"]
    x1: int = Field(ge=0, le=1000)
    y1: int = Field(ge=0, le=1000)
    x2: int = Field(ge=0, le=1000)
    y2: int = Field(ge=0, le=1000)
    duration: float = Field(default=0.4, ge=0.0, le=10.0)


class ScrollAction(BaseModel):
    """Scroll at normalized `(x, y)` coordinates."""

    type: Literal["scroll"]
    x: int = Field(ge=0, le=1000)
    y: int = Field(ge=0, le=1000)
    direction: Literal["up", "down", "left", "right"] = "down"
    amount: int = Field(default=3, ge=1, le=50)


class TypeAction(BaseModel):
    """Type or paste text into the currently focused input."""

    type: Literal["type"]
    text: str = Field(min_length=1)


class KeyAction(BaseModel):
    """Press a single key or key combination (e.g., `["ctrl", "c"]`)."""

    type: Literal["key"]
    keys: list[str] = Field(min_length=1, max_length=5)


class OpenAppAction(BaseModel):
    """Launch an application by name."""

    type: Literal["open_app"]
    name: str = Field(min_length=1)


class OpenUrlAction(BaseModel):
    """Open a URL in the default web browser."""

    type: Literal["open_url"]
    url: str = Field(min_length=1)


class WaitAction(BaseModel):
    """Pause execution for up to 10 seconds."""

    type: Literal["wait"]
    seconds: float = Field(default=1.0, gt=0.0, le=10.0)


class ScreenshotZoomAction(BaseModel):
    """Request a zoomed-in crop around a grid cell (no OS input performed)."""

    type: Literal["screenshot_zoom"]
    cell: str = Field(min_length=2, max_length=4)


Action = Annotated[
    (
        ClickAction
        | MoveAction
        | DragAction
        | ScrollAction
        | TypeAction
        | KeyAction
        | OpenAppAction
        | OpenUrlAction
        | WaitAction
        | ScreenshotZoomAction
    ),
    Field(discriminator="type"),
]


class ModelReply(BaseModel):
    """Strict JSON contract expected from the vision LLM on every step."""

    thought: str = Field(min_length=1)
    status: Literal["continue", "done", "need_user", "failed"]
    message: str | None = None
    actions: list[Action] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def _validate_message_when_not_continuing(self) -> ModelReply:
        if self.status != "continue" and not (self.message and self.message.strip()):
            raise ValueError(f"'message' is required when status is '{self.status}'.")
        return self


class ModelReplyParseError(ValueError):
    """Raised when a model's raw text cannot be parsed into a valid `ModelReply`."""


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_first_json_object(text: str) -> str | None:
    """Scan `text` for the first balanced `{...}` JSON object substring."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape = False

    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def parse_model_reply(text: str) -> ModelReply:
    """Extract and validate a `ModelReply` from raw LLM output.

    Handles raw JSON, markdown ````json ... ```` fences, and extra surrounding prose.
    Raises `ModelReplyParseError` with a clear correction hint on failure.
    """
    if not text or not text.strip():
        raise ModelReplyParseError("Empty response from model; expected a JSON object.")

    stripped = text.strip()
    candidate = stripped

    if not stripped.startswith("{"):
        fence_match = _FENCE_RE.search(stripped)
        if fence_match:
            candidate = fence_match.group(1).strip()
        else:
            extracted = _extract_first_json_object(stripped)
            if extracted is None:
                raise ModelReplyParseError(
                    "No JSON object found in model reply. "
                    "Respond with strict JSON matching the ModelReply schema."
                )
            candidate = extracted

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        extracted = _extract_first_json_object(candidate)
        if extracted and extracted != candidate:
            try:
                data = json.loads(extracted)
            except json.JSONDecodeError as inner_exc:
                raise ModelReplyParseError(
                    f"Invalid JSON syntax at line {inner_exc.lineno}, "
                    f"col {inner_exc.colno}: {inner_exc.msg}."
                ) from inner_exc
        else:
            raise ModelReplyParseError(
                f"Invalid JSON syntax at line {exc.lineno}, col {exc.colno}: {exc.msg}."
            ) from exc

    if not isinstance(data, dict):
        raise ModelReplyParseError("Model reply JSON must be an object at the top level.")

    try:
        return ModelReply.model_validate(data)
    except ValidationError as exc:
        errors = "; ".join(
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ModelReplyParseError(f"Schema validation failed: {errors}") from exc
