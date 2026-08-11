"""
Assembles the DocMind agentic RAG graph using LangGraph.

Graph shape:

    input_guardrail
          |
    (blocked? -> END)
          |
    route_query -> retrieve_local -> rerank -> check_sufficiency
                                                     |
                          insufficient ---- YES -----+---- NO (sufficient)
                                |                            |
                        web_search_fallback                  |
                                |                             |
                                +--------------> generate <---+
                                                     |
                                                self_verify
                                                     |
                                               output_guardrail
                                                     |
                                                    END
"""
from __future__ import annotations

import os

from langgraph.graph import StateGraph, END
from loguru import logger

from app.agents.state import RAGState
from app.agents.nodes import (
    input_guardrail,
    route_query,
    retrieve_local,
    rerank_node,
    check_sufficiency,
    web_search_fallback,
    generate,
    self_verify,
    output_guardrail,
)
from app.core.config import settings

if settings.langchain_tracing_v2 and settings.langchain_api_key:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
    logger.info(f"LangSmith tracing enabled for project '{settings.langchain_project}'")


def _sufficiency_branch(state: RAGState) -> str:
    return "sufficient" if state.get("context_sufficient") else "insufficient"


def _guardrail_branch(state: RAGState) -> str:
    return "blocked" if state.get("blocked") else "allowed"


def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("input_guardrail", input_guardrail)
    graph.add_node("route_query", route_query)
    graph.add_node("retrieve_local", retrieve_local)
    graph.add_node("rerank", rerank_node)
    graph.add_node("check_sufficiency", check_sufficiency)
    graph.add_node("web_search_fallback", web_search_fallback)
    graph.add_node("generate", generate)
    graph.add_node("self_verify", self_verify)
    graph.add_node("output_guardrail", output_guardrail)

    graph.set_entry_point("input_guardrail")
    graph.add_conditional_edges(
        "input_guardrail",
        _guardrail_branch,
        {
            "blocked": END,
            "allowed": "route_query",
        },
    )

    graph.add_edge("route_query", "retrieve_local")
    graph.add_edge("retrieve_local", "rerank")
    graph.add_edge("rerank", "check_sufficiency")

    graph.add_conditional_edges(
        "check_sufficiency",
        _sufficiency_branch,
        {
            "sufficient": "generate",
            "insufficient": "web_search_fallback",
        },
    )
    graph.add_edge("web_search_fallback", "generate")
    graph.add_edge("generate", "self_verify")
    graph.add_edge("self_verify", "output_guardrail")
    graph.add_edge("output_guardrail", END)

    return graph.compile()


rag_graph = build_graph()

# Short, purely conversational replies ("okay", "thanks", "got it"...) aren't real
# questions — running them through retrieval/web-search produces nonsense (e.g. a
# dictionary definition of the word "okay"). Catch these before the graph runs.
_TRIVIAL_REPLIES = {
    "ok", "okay", "k", "kk", "thanks", "thank you", "thx", "cool", "nice",
    "got it", "sure", "alright", "great", "good", "yep", "yes", "no", "sounds good",
    "perfect", "awesome", "cool thanks", "noted",
}


def _is_trivial_reply(query: str) -> bool:
    normalized = query.strip().lower().strip("!.,")
    return normalized in _TRIVIAL_REPLIES


def run_query(query: str, history: list[dict] | None = None) -> RAGState:
    if _is_trivial_reply(query):
        return {
            "query": query,
            "answer": "You're welcome! Let me know if you have another question about the ingested documents.",
            "citations": [],
            "confidence": 1.0,
            "provider_used": "none (trivial reply, skipped pipeline)",
            "trace": ["Detected trivial conversational reply -> skipped retrieval/generation pipeline"],
        }

    initial_state: RAGState = {"query": query, "history": history or [], "trace": []}
    final_state = rag_graph.invoke(initial_state)
    return final_state
