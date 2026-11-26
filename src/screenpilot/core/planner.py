"""Planner for building prompts and parsing strict JSON action plans."""

from __future__ import annotations

from collections.abc import Sequence

from screenpilot.core.schema import ModelReply, ModelReplyParseError, parse_model_reply
from screenpilot.llm.model_router import ModelRouter
from screenpilot.llm.prompts import build_messages, build_system_prompt
from screenpilot.screen.capture import CapturedFrame


class Planner:
    """Queries the `ModelRouter` and parses strict `ModelReply` JSON with self-correction."""

    def __init__(self, router: ModelRouter, system_prompt: str | None = None) -> None:
        self.router = router
        self.system_prompt = system_prompt or build_system_prompt()

    async def plan(
        self,
        goal: str,
        frame: CapturedFrame,
        history: Sequence[str],
        *,
        escalate_to_cloud: bool = False,
    ) -> ModelReply:
        """Request the next plan step from the VLM, escalating local failures to cloud."""
        messages = build_messages(
            goal=goal,
            frame=frame,
            history=history,
            system_prompt=self.system_prompt,
        )
        was_local = self.router.last_working_is_local
        raw = await self.router.chat(messages, prefer_cloud=escalate_to_cloud)
        try:
            return parse_model_reply(raw)
        except ModelReplyParseError as exc:
            escalate = (not escalate_to_cloud) and (was_local or self.router.last_working_is_local)
            correction_messages = list(messages) + [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        f"Your previous reply was invalid ({exc}). "
                        "Reply with ONLY a valid JSON object matching the schema."
                    ),
                },
            ]
            retry_raw = await self.router.chat(
                correction_messages if not escalate else messages,
                prefer_cloud=escalate,
            )
            return parse_model_reply(retry_raw)
