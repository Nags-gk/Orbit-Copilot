"""
One adapter per provider. Each returns (answer_text, tool_calls).

Adapters call the same functions the WebSocket handler calls, so the eval
measures the shipped code, not a copy of it.
"""
from __future__ import annotations

from orbit_copilot.config import get_settings
from orbit_copilot.db import orbit_session

from .seed import USER


async def demo(message: str):
    from orbit_copilot.providers.demo_provider import handle_demo_message
    async with orbit_session() as db:
        return await handle_demo_message(message, db, USER)


async def local(message: str):
    from orbit_copilot.providers.local_provider import local_chat_response
    async with orbit_session() as db:
        return await local_chat_response(message, db, USER)


async def gemini(message: str):
    from orbit_copilot.providers.gemini_provider import gemini_chat_response
    async with orbit_session() as db:
        return await gemini_chat_response(message, db, USER)


class _Sink:
    """Stands in for the WebSocket the Claude loop streams to."""

    async def send_json(self, event: dict) -> None:
        pass


async def anthropic(message: str):
    from orbit_copilot.api.chat import _anthropic_agent_loop
    calls: list[dict] = []
    text = await _anthropic_agent_loop(_Sink(), [{"role": "user", "content": message}], USER, calls)
    return text, calls


TARGETS = {"demo": demo, "local": local, "gemini": gemini, "anthropic": anthropic}


def model_name(target: str) -> str:
    settings = get_settings()
    return {
        "demo": "keyword rules (no model)",
        "local": settings.local_model_name,
        "gemini": "gemini-2.5-flash",
        "anthropic": settings.default_model,
    }[target]
