"""
Live web search fallback tool, used by the LangGraph router when local
document context is judged insufficient to answer the query. Uses Tavily's
free tier (built for LLM agent use, cleaner output than raw scraping).
"""
from __future__ import annotations

from tavily import TavilyClient
from loguru import logger

from app.core.config import settings

_client = TavilyClient(api_key=settings.tavily_api_key) if settings.tavily_api_key else None


def web_search(query: str, max_results: int = 5) -> list[dict]:
    if _client is None:
        logger.info("No Tavily API key set — web search fallback unavailable")
        return []

    try:
        results = _client.search(query=query, max_results=max_results, search_depth="basic")
        return [
            {
                "text": r.get("content", ""),
                "source": r.get("url", ""),
                "title": r.get("title", r.get("url", "web result")),
            }
            for r in results.get("results", [])
        ]
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Tavily search failed: {e}")
        return []
