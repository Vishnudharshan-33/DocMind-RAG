"""
DocMind — Streamlit frontend.
Talks to the FastAPI backend over HTTP. Run backend first (see README).
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("DOCMIND_API_URL", "http://localhost:8000")

st.set_page_config(page_title="DocMind — Agentic RAG", page_icon="🧠", layout="wide")

st.title("🧠 DocMind — Real-Time Agentic RAG Assistant")
st.caption("Groq → OpenAI failover · Hybrid retrieval (Qdrant + BM25) · Cohere rerank · Tavily web fallback · Self-verified answers")

with st.sidebar:
    st.header("📥 Ingest documents")

    tab1, tab2, tab3 = st.tabs(["PDF", "URL", "GitHub repo"])

    with tab1:
        pdf_file = st.file_uploader("Upload a PDF", type=["pdf"])
        if st.button("Ingest PDF", disabled=pdf_file is None):
            with st.spinner("Parsing, chunking, embedding..."):
                files = {"file": (pdf_file.name, pdf_file.getvalue(), "application/pdf")}
                resp = requests.post(f"{API_URL}/ingest/pdf", files=files, timeout=120)
                if resp.ok:
                    st.success(f"Ingested {resp.json()['chunks_ingested']} chunks")
                else:
                    st.error(resp.json().get("detail", "Ingestion failed"))

    with tab2:
        url = st.text_input("Live URL to scrape")
        if st.button("Ingest URL", disabled=not url):
            with st.spinner("Fetching and indexing page..."):
                resp = requests.post(f"{API_URL}/ingest/url", json={"url": url}, timeout=60)
                if resp.ok:
                    st.success(f"Ingested {resp.json()['chunks_ingested']} chunks")
                else:
                    st.error(resp.json().get("detail", "Ingestion failed"))

    with tab3:
        repo = st.text_input("GitHub repo (owner/name)", placeholder="Vishnudharshan-33/pyspark-materials")
        branch = st.text_input("Branch", value="main")
        if st.button("Ingest GitHub repo", disabled=not repo):
            with st.spinner("Pulling repo files and indexing..."):
                resp = requests.post(f"{API_URL}/ingest/github", json={"repo": repo, "branch": branch}, timeout=120)
                if resp.ok:
                    st.success(f"Ingested {resp.json()['chunks_ingested']} chunks")
                else:
                    st.error(resp.json().get("detail", "Ingestion failed"))

    st.divider()
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        st.metric("Chunks in vector store", health.get("chunks_in_store", 0))
    except Exception:
        st.warning("Backend not reachable — is FastAPI running?")

    st.divider()
    if st.button("🧹 Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    if st.button("Run evaluation (RAGAS)"):
        with st.spinner("Running eval set through the pipeline..."):
            resp = requests.post(f"{API_URL}/eval/run", timeout=300)
            if resp.ok:
                st.json(resp.json())
            else:
                st.error("Eval run failed — check backend logs")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_assistant_meta(meta: dict, key_prefix: str) -> None:
    """Renders the confidence/provider/sources/trace block for an assistant answer.
    Shared by both the history loop and the just-answered current turn, so the
    metadata appears immediately instead of only on the next rerun."""
    cols = st.columns(3)
    cols[0].metric("Confidence", f"{meta['confidence']:.0%}")
    cols[1].metric("Provider", meta["provider_used"])
    citations = [c for c in meta.get("citations", []) if c]  # drop blank/falsy entries
    cols[2].metric("Sources used", len(citations))
    if citations:
        with st.expander("Sources", key=f"sources_{key_prefix}"):
            for c in citations:
                st.write(f"- {c}")
    if meta.get("trace"):
        with st.expander("Agent trace (what the graph actually did)", key=f"trace_{key_prefix}"):
            for step in meta["trace"]:
                st.write(f"→ {step}")


for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "meta" in msg:
            render_assistant_meta(msg["meta"], key_prefix=f"hist_{idx}")

if prompt := st.chat_input("Ask a question about your ingested documents..."):
    # send recent turns (excluding the message we're about to ask) so the backend
    # can resolve follow-ups like "what about its scope?" against prior context
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-8:]
    ]

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing → retrieving → reranking → generating → verifying..."):
            resp = requests.post(
                f"{API_URL}/query",
                json={"query": prompt, "history": history_payload},
                timeout=120,
            )
            if resp.ok:
                data = resp.json()
                st.markdown(data["answer"])
                render_assistant_meta(data, key_prefix="current")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["answer"],
                    "meta": data,
                })
            else:
                error = resp.json().get("detail", "Query failed")
                st.error(error)
                st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {error}"})
