"""
Shared state object passed between LangGraph nodes.
"""
from __future__ import annotations

from typing import TypedDict, Literal


class Source(TypedDict):
    text: str
    source: str
    title: str


class RAGState(TypedDict, total=False):
    query: str
    history: list[dict]  # [{"role": "user"|"assistant", "content": str}, ...] prior turns, most recent last
    blocked: bool  # set by input_guardrail if the query itself looked like an injection attempt
    rewritten_query: str
    route: Literal["local", "web", "both"]
    retrieved_chunks: list[Source]
    reranked_chunks: list[Source]
    web_chunks: list[Source]
    context_sufficient: bool
    answer: str
    citations: list[str]
    confidence: float
    provider_used: str
    trace: list[str]  # human-readable step log, shown in UI for transparency
