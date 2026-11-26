"""Intent classification: separate casual chat from actionable desktop tasks."""

from __future__ import annotations

import re
from typing import Any, Literal

Intent = Literal["chat", "task"]

_TASK_VERBS = re.compile(
    r"\b(?:open|launch|start|close|quit|exit|click|double[- ]click|right[- ]click|"
    r"move|drag|scroll|type|write|enter|press|hit|copy|paste|cut|save|delete|remove|"
    r"create|make|search|look up|find|play|pause|resume|stop|compute|calculate|"
    r"go to|navigate|visit|browse|install|download|zoom|check my screen|take a screenshot|"
    r"switch to|minimize|maximize|send)\b",
    re.IGNORECASE,
)

_CHAT_PATTERNS = re.compile(
    r"^(?:hi|hello|hey|good morning|good afternoon|good evening|yo|sup|howdy|"
    r"how are you|are you there|are you listening|are you free|who are you|"
    r"what can you do|what do you do|help|thanks|thank you|bye|goodbye)\b",
    re.IGNORECASE,
)


def classify_intent(text: str) -> Intent:
    """Fast rule-based classifier returning `'chat'` or `'task'`."""
    cleaned = text.strip()
    if not cleaned:
        return "chat"

    if _TASK_VERBS.search(cleaned):
        return "task"

    if _CHAT_PATTERNS.search(cleaned):
        return "chat"

    # Short questions or conversational remarks without action verbs -> chat
    return "chat"


async def classify_intent_with_llm(text: str, router: Any) -> Intent:
    """Classify ambiguous messages via a fast text-only LLM call (fallback to rule)."""
    rule_guess = classify_intent(text)
    if rule_guess == "chat" and _CHAT_PATTERNS.search(text.strip()):
        return "chat"
    if _TASK_VERBS.search(text.strip()):
        return "task"

    try:
        reply = await router.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Classify the user message as either CHAT (conversation/question not "
                        "needing screen control) or TASK (requires controlling the computer). "
                        "Reply with one word: CHAT or TASK."
                    ),
                },
                {"role": "user", "content": text},
            ],
            temperature=0.0,
            max_tokens=10,
        )
        return "chat" if "chat" in reply.strip().lower() else "task"
    except Exception:
        return rule_guess
