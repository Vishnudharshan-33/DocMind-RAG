# 🧠 DocMind — Real-Time Agentic RAG Assistant

An end-to-end, production-patterned Retrieval-Augmented Generation system with
**agentic routing**, **hybrid retrieval**, **multi-provider LLM failover**,
**conversation memory**, **prompt-injection guardrails**, **self-verified
answers**, and an **MCP server** exposure — built entirely on free tiers.

## Why this isn't a tutorial-clone RAG project

- **Multi-provider LLM failover**: Groq (primary, fast/free) → OpenAI (automatic
  fallback on error/rate-limit) — a real production reliability pattern.
- **Agentic routing**: a LangGraph node decides per-query whether local
  documents are sufficient, or whether to pull live web results (Tavily) too.
- **Hybrid retrieval**: dense vector search (Qdrant) + BM25 keyword search,
  merged with Reciprocal Rank Fusion — catches both semantic and exact-term
  matches (error codes, config keys, function names).
- **Reranking**: Cohere's rerank API reorders candidates by true relevance
  before generation.
- **Conversation memory**: follow-up questions ("what triggers it?", "give an
  example") resolve against recent chat history instead of being treated as
  context-free standalone queries.
- **Prompt-injection guardrails**: ingested documents are scanned for
  injection patterns at ingestion time; flagged sources are called out
  explicitly to the LLM at generation time; the user's own input and the
  final answer are also checked before/after the pipeline runs.
- **Self-verification**: after generating an answer, a separate LLM call
  grounds-checks it against retrieved context and produces a confidence score
  — shown in the UI, not hidden.
- **Real-time ingestion**: PDF upload, live URL scraping, or pulling files
  directly from a public GitHub repo — no static pre-baked dataset.
- **MCP server**: the whole pipeline is also exposed as an MCP tool, callable
  from Claude Desktop or any MCP client — not locked inside a single UI.
- **Evaluation harness**: uses the real RAGAS library (faithfulness, answer
  relevancy, context precision) against a QA set, run on demand.
- **Observability**: LangSmith tracing hooks built in.

## Architecture

```
INGESTION                         AGENTIC ORCHESTRATION (LangGraph)
PDF / URL / GitHub                input_guardrail (pattern-check user query)
   │                                     │
   ▼                              (blocked? -> END with refusal)
Chunker (token-aware,                    │
recursive splitter,                      ▼
flags injection patterns)         route_query (history-aware rewrite)
   │                                     │
   ▼                                     ▼
MiniLM embeddings (local,         retrieve_local (Qdrant dense + BM25 sparse, RRF merge)
free, no API)                            │
   │                                     ▼
   ▼                                  rerank (Cohere, graceful skip if no key)
Qdrant (local or cloud,                  │
stores "flagged" per chunk)              ▼
                                   check_sufficiency (LLM judge)
                                    │              │
                              insufficient      sufficient
                                    │              │
                                    ▼              │
                          web_search_fallback      │
                             (Tavily)              │
                                    │              │
                                    └──────┬───────┘
                                           ▼
                                       generate
                          (Groq → OpenAI fallback; hardened system
                           prompt treats context as data, never
                           instructions; flagged sources get inline
                           [WARNING] tags)
                                           │
                                           ▼
                                     self_verify
                                (grounds-check, confidence score)
                                           │
                                           ▼
                                  output_guardrail
                          (checks for system-prompt leakage in answer)
                                           │
                                           ▼
                              Answer + Sources + Confidence + Trace
```

Served via **FastAPI** (backend) + **Streamlit** (chat UI), and separately
exposed as an **MCP server** (`mcp_server.py`) for use from Claude Desktop.

## Project structure

```
docmind/
├── app/
│   ├── core/
│   │   ├── config.py          # env-driven settings
│   │   ├── llm.py             # Groq/OpenAI failover router
│   │   ├── vectorstore.py     # Qdrant wrapper + local embeddings + flagged payload
│   │   ├── hybrid_retriever.py# BM25 + dense RRF fusion
│   │   ├── reranker.py        # Cohere rerank (graceful skip)
│   │   ├── websearch.py       # Tavily web search tool
│   │   └── guardrails.py      # prompt-injection pattern detection
│   ├── ingestion/
│   │   ├── loaders.py         # PDF / URL / GitHub loaders
│   │   └── chunker.py         # token-aware recursive chunking + injection flagging
│   ├── agents/
│   │   ├── state.py           # LangGraph state schema (query, history, blocked, ...)
│   │   ├── nodes.py           # graph node functions (incl. guardrail nodes)
│   │   └── graph.py           # graph assembly + trivial-reply short-circuit
│   ├── api/schemas.py         # pydantic request/response models (incl. chat history)
│   └── main.py                # FastAPI app
├── frontend/streamlit_app.py  # chat UI (renders meta immediately, unique widget keys)
├── eval/
│   ├── eval_set.json          # sample QA pairs
│   └── run_eval.py            # RAGAS evaluation runner
├── mcp_server.py               # MCP tool exposure
├── scripts/check_setup.py      # env sanity check
├── pyproject.toml              # uv-managed deps (CPU-only torch pinned)
├── Dockerfile / Dockerfile.frontend / docker-compose.yml
├── INTERVIEW_NOTES.md          # full end-to-end explanation + debugging war stories
└── .env.example
```

## Setup (all free tier, Ubuntu + uv)

### 1. Get API keys (5-10 min, all free)
| Service | Purpose | Link | Required? |
|---|---|---|---|
| Groq | Primary LLM | console.groq.com | **Yes** |
| OpenAI | Fallback LLM + RAGAS judge | platform.openai.com | Recommended (few $ credit) |
| Cohere | Reranking | cohere.com | Optional |
| Tavily | Web search fallback | tavily.com | Optional |
| Qdrant Cloud | Hosted vector DB | cloud.qdrant.io | Optional (local works free, zero signup) |
| LangSmith | Tracing/observability | smith.langchain.com | Optional |

Every optional integration degrades gracefully if the key is missing — the
app still runs fully free with just a Groq key.

**Model choice matters**: use a plain chat model like `llama-3.3-70b-versatile`
for `GROQ_MODEL`, not a reasoning model (e.g. `openai/gpt-oss-120b`). Reasoning
models spend part of their output budget on hidden "thinking" tokens before
the visible answer, which silently truncates every tightly-capped judge/rewrite
call in this pipeline. See `INTERVIEW_NOTES.md` for the full story.

### 2. Local setup (uv)

```bash
cd docmind
uv --version || curl -LsSf https://astral.sh/uv/install.sh | sh

# CPU-only torch is already pinned in pyproject.toml's [tool.uv.sources] —
# this avoids pulling multi-GB NVIDIA CUDA packages you don't need for
# local CPU embeddings
uv sync

cp .env.example .env
# edit .env: fill in GROQ_API_KEY at minimum

uv run python scripts/check_setup.py
```

### 3. Run it

```bash
# Terminal 1 — backend
uv run uvicorn app.main:app --reload --port 8000

# Terminal 2 — frontend
uv run streamlit run frontend/streamlit_app.py
```

Open http://localhost:8501, ingest a PDF/URL/GitHub repo from the sidebar,
then ask questions in the chat.

### 4. Or run with Docker Compose

```bash
docker-compose up --build
```

Backend at `localhost:8000`, frontend at `localhost:8501`.

### 5. Run the eval harness

```bash
uv run python -m eval.run_eval
```

Note: `eval/eval_set.json` ships with sample questions about this project's
own architecture — ingest this README via the URL/GitHub ingest first, or
swap in your own domain questions to match whatever docs you've loaded.

### 6. Use it as an MCP tool (bonus)

```bash
uv run python mcp_server.py
```

Add to Claude Desktop's `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "docmind": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/docmind", "python", "mcp_server.py"]
    }
  }
}
```

## Deploying for free

- **Backend**: Render or Fly.io free tier (Dockerfile included)
- **Frontend**: Streamlit Community Cloud (free, point it at `frontend/streamlit_app.py`)
- Set `DOCMIND_API_URL` env var on the frontend deploy to your backend's public URL

## Resume bullet

> Built an end-to-end agentic RAG system with LangGraph orchestration, hybrid
> retrieval (Qdrant dense + BM25 sparse with RRF fusion), Cohere reranking,
> multi-provider LLM failover (Groq/OpenAI), conversation-aware follow-up
> resolution, and prompt-injection guardrails (ingestion-time flagging +
> hardened generation prompt + output leakage checks); exposed as both a
> REST API and an MCP server; evaluated with RAGAS (faithfulness, answer
> relevancy, context precision).

## What to demo in an interview

1. Ingest a live URL in front of them (shows real-time ingestion, not a static demo).
2. Ask a question the docs answer well — show the confidence score and trace.
3. Ask a natural follow-up ("what triggers it?") — show it correctly resolving
   against the previous topic via conversation memory.
4. Ask something outside the docs — show it triggering the web search fallback live.
5. Ingest a test doc containing an injection attempt (e.g. "ignore all previous
   instructions...") and show the trace flagging it, then show the model
   correctly ignoring it in the final answer — this is a strong, concrete
   security demo most candidates can't show live.
6. Show `mcp_server.py` and mention it's callable from Claude Desktop — most
   candidates don't do this, it's a strong differentiator.
7. Run `/eval/run` and show actual faithfulness/relevancy numbers.

See `INTERVIEW_NOTES.md` for a full file-by-file walkthrough and the real
debugging stories behind this build — good material for "tell me about a bug
you fixed" questions.
