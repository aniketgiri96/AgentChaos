"""Thin async LLM client wrapper supporting OpenAI and Anthropic APIs."""

from __future__ import annotations

import asyncio
import logging

from openai import AsyncOpenAI

from agentchaos.config import Config

logger = logging.getLogger(__name__)

# Retryable status codes / error types
_RETRYABLE = ("rate_limit_error", "timeout", "overloaded_error", "server_error")
_MAX_RETRIES = 5
_BASE_DELAY = 1.0


class LLMClient:
    """Unified async LLM client. Currently wraps the OpenAI-compatible API."""

    def __init__(self, config: Config) -> None:
        self._config = config
        api_key = config.openai_api_key or None
        self._openai = AsyncOpenAI(api_key=api_key)

    async def complete(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Send a chat completion request with automatic retry."""
        model = model or self._config.llm.agent_model
        temperature = temperature if temperature is not None else self._config.llm.temperature
        max_tokens = max_tokens or self._config.llm.max_tokens

        for attempt in range(_MAX_RETRIES):
            try:
                resp = await self._openai.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:
                err_type = getattr(exc, "type", "") or type(exc).__name__
                if any(r in str(err_type).lower() for r in _RETRYABLE) and attempt < _MAX_RETRIES - 1:
                    delay = _BASE_DELAY * (2 ** attempt)
                    logger.warning("LLM call failed (attempt %d/%d): %s — retrying in %.1fs",
                                   attempt + 1, _MAX_RETRIES, exc, delay)
                    await asyncio.sleep(delay)
                else:
                    raise

        raise RuntimeError("LLM call failed after all retries")  # unreachable, but satisfies type checker
