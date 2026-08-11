"""
Document loaders — real-time ingestion from three source types:
  1. PDF upload (bytes)
  2. Live URL scrape (trafilatura, handles modern JS-lite pages better than bs4 alone)
  3. GitHub repo (pulls raw file contents via GitHub API, no auth needed for public repos)

Each loader returns a list of {"text": str, "source": str, "title": str} dicts,
which are then handed to the chunker.
"""
from __future__ import annotations

import io
import re

import requests
import trafilatura
from pypdf import PdfReader
from loguru import logger


def load_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    reader = PdfReader(io.BytesIO(file_bytes))
    docs = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            docs.append({
                "text": text,
                "source": f"{filename}#page={i + 1}",
                "title": filename,
            })
    logger.info(f"Loaded PDF '{filename}': {len(docs)} pages with text")
    return docs


def load_url(url: str) -> list[dict]:
    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        # fall back to plain requests if trafilatura's fetcher is blocked
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        downloaded = resp.text

    text = trafilatura.extract(downloaded, include_comments=False, include_tables=True)
    if not text:
        raise ValueError(f"Could not extract readable content from {url}")

    title_match = re.search(r"<title>(.*?)</title>", downloaded, re.IGNORECASE | re.DOTALL)
    title = title_match.group(1).strip() if title_match else url

    logger.info(f"Loaded URL '{url}': {len(text)} chars")
    return [{"text": text, "source": url, "title": title}]


def load_github_repo(repo: str, branch: str = "main", extensions: tuple[str, ...] = (".md", ".py", ".txt", ".rst")) -> list[dict]:
    """
    repo: "owner/name" format, e.g. "Vishnudharshan-33/pyspark-materials"
    Pulls the repo file tree via GitHub API, then fetches raw content for matching files.
    Works unauthenticated for public repos (rate-limited to 60 req/hr by GitHub).
    """
    tree_url = f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1"
    resp = requests.get(tree_url, timeout=15)
    if resp.status_code == 404:
        # try 'master' if 'main' doesn't exist
        tree_url = f"https://api.github.com/repos/{repo}/git/trees/master?recursive=1"
        resp = requests.get(tree_url, timeout=15)
    resp.raise_for_status()

    tree = resp.json().get("tree", [])
    file_paths = [item["path"] for item in tree if item["type"] == "blob" and item["path"].endswith(extensions)]

    docs = []
    for path in file_paths[:50]:  # cap to keep ingestion fast for a demo
        raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{path}"
        r = requests.get(raw_url, timeout=15)
        if r.status_code == 200 and r.text.strip():
            docs.append({
                "text": r.text,
                "source": f"github:{repo}/{path}",
                "title": path,
            })

    logger.info(f"Loaded GitHub repo '{repo}': {len(docs)} files")
    return docs
