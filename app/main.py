"""
DocMind FastAPI backend.

Endpoints:
  POST /ingest/pdf      - upload a PDF file
  POST /ingest/url      - scrape and ingest a live URL
  POST /ingest/github   - pull and ingest files from a public GitHub repo
  POST /query           - ask a question, runs the full agentic RAG graph
  POST /eval/run        - run the RAGAS evaluation harness against eval/eval_set.json
  GET  /health          - basic health check
"""
from __future__ import annotations

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.api.schemas import (
    QueryRequest, QueryResponse,
    IngestURLRequest, IngestGitHubRequest, IngestResponse,
)
from app.ingestion.loaders import load_pdf, load_url, load_github_repo
from app.ingestion.chunker import chunk_documents
from app.core.vectorstore import vector_store
from app.core.hybrid_retriever import hybrid_retriever
from app.agents.graph import run_query

app = FastAPI(
    title="DocMind API",
    description="Real-time agentic RAG assistant — Groq/OpenAI failover, hybrid retrieval, self-verifying answers.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "chunks_in_store": vector_store.count()}


def _ingest_and_index(docs: list[dict]) -> IngestResponse:
    chunks = chunk_documents(docs)
    n = vector_store.upsert_chunks(chunks)
    hybrid_retriever.refresh_bm25_index()
    return IngestResponse(chunks_ingested=n, total_chunks_in_store=vector_store.count())


@app.post("/ingest/pdf", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are supported")
    content = await file.read()
    try:
        docs = load_pdf(content, file.filename)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Failed to parse PDF: {e}") from e
    return _ingest_and_index(docs)


@app.post("/ingest/url", response_model=IngestResponse)
def ingest_url(req: IngestURLRequest):
    try:
        docs = load_url(req.url)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Failed to load URL: {e}") from e
    return _ingest_and_index(docs)


@app.post("/ingest/github", response_model=IngestResponse)
def ingest_github(req: IngestGitHubRequest):
    try:
        docs = load_github_repo(req.repo, branch=req.branch)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Failed to load GitHub repo: {e}") from e
    if not docs:
        raise HTTPException(400, "No matching files found in repo")
    return _ingest_and_index(docs)


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if vector_store.count() == 0:
        raise HTTPException(400, "No documents ingested yet — ingest a PDF, URL, or GitHub repo first")
    try:
        history = [{"role": t.role, "content": t.content} for t in req.history]
        result = run_query(req.query, history=history)
    except Exception as e:  # noqa: BLE001
        logger.exception("Query failed")
        raise HTTPException(500, f"Query failed: {e}") from e

    return QueryResponse(
        answer=result.get("answer", ""),
        citations=list(dict.fromkeys(result.get("citations", []))),  # dedupe, keep order
        confidence=result.get("confidence", 0.0),
        provider_used=result.get("provider_used", "unknown"),
        trace=result.get("trace", []),
    )


@app.post("/eval/run")
def eval_run():
    from eval.run_eval import run_evaluation
    return run_evaluation()
