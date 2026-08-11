"""
Multi-provider LLM client.

Primary: Groq (fast, free tier, Llama 3.3 70B)
Fallback: OpenAI (gpt-4o-mini) — triggered automatically on:
  - Groq API error (rate limit, timeout, 5xx)
  - Groq request exceeding a hard timeout

This failover pattern is the same one used in production LLM apps that
can't afford a single point of failure on one provider's uptime/quota.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from groq import Groq
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from loguru import logger

from app.core.config import settings


@dataclass
class LLMResponse:
    text: str
    provider: str  # "groq" | "openai"
    model: str
    latency_ms: float


class LLMRouter:
    """Routes chat completions to Groq first, falls back to OpenAI on failure."""

    def __init__(self) -> None:
        self._groq = Groq(api_key=settings.groq_api_key) if settings.groq_api_key else None
        self._openai = OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.5, min=0.5, max=4))
    def _call_groq(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        resp = self._groq.chat.completions.create(
            model=settings.groq_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.5, min=0.5, max=4))
    def _call_openai(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        resp = self._openai.chat.completions.create(
            model=settings.openai_model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        start = time.time()

        if self._groq is not None:
            try:
                text = self._call_groq(messages, temperature, max_tokens)
                return LLMResponse(
                    text=text,
                    provider="groq",
                    model=settings.groq_model,
                    latency_ms=(time.time() - start) * 1000,
                )
            except Exception as e:  # noqa: BLE001 - intentionally broad, this is the failover trigger
                logger.warning(f"Groq call failed ({e}); falling back to OpenAI")

        if self._openai is not None:
            try:
                text = self._call_openai(messages, temperature, max_tokens)
                return LLMResponse(
                    text=text,
                    provider="openai",
                    model=settings.openai_model,
                    latency_ms=(time.time() - start) * 1000,
                )
            except Exception as e:  # noqa: BLE001
                logger.error(f"OpenAI fallback also failed: {e}")
                raise RuntimeError("Both Groq and OpenAI providers failed") from e

        raise RuntimeError("No LLM provider configured. Set GROQ_API_KEY and/or OPENAI_API_KEY.")


llm_router = LLMRouter()
