"""
Evaluation harness using RAGAS.

Runs every question in eval_set.json through the actual DocMind pipeline
(run_query), collects (question, answer, retrieved contexts, ground_truth),
and scores with RAGAS metrics:
  - faithfulness       : is the answer grounded in the retrieved context?
  - answer_relevancy   : does the answer actually address the question?
  - context_precision  : are the retrieved chunks relevant to the question?

Note: by default the eval_set.json questions are about DocMind's own
architecture (README-style content). Ingest this project's README (or your
own domain doc set) before running eval, or replace eval_set.json with
questions matched to whatever you've ingested.

Usage:
  python -m eval.run_eval          (CLI)
  POST /eval/run                   (via API, see app/main.py)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from datasets import Dataset
from loguru import logger

from app.agents.graph import run_query

EVAL_SET_PATH = Path(__file__).parent / "eval_set.json"


def run_evaluation() -> dict:
    with open(EVAL_SET_PATH) as f:
        eval_set = json.load(f)

    questions, answers, contexts, ground_truths = [], [], [], []

    for item in eval_set:
        logger.info(f"Evaluating: {item['question']}")
        result = run_query(item["question"])
        chunks = result.get("reranked_chunks", []) + result.get("web_chunks", [])

        questions.append(item["question"])
        answers.append(result.get("answer", ""))
        contexts.append([c["text"] for c in chunks] or [""])
        ground_truths.append(item["ground_truth"])

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, answer_relevancy, context_precision

        # RAGAS defaults to OpenAI for its judge model; requires OPENAI_API_KEY.
        result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision])
        scores = {k: float(v) for k, v in result.items()}
    except Exception as e:  # noqa: BLE001
        logger.warning(f"RAGAS scoring failed ({e}); returning raw run data only. "
                        f"Set OPENAI_API_KEY for RAGAS's judge model to enable scoring.")
        scores = {"error": str(e)}

    return {
        "num_questions": len(questions),
        "scores": scores,
        "runs": [
            {"question": q, "answer": a, "num_contexts": len(c)}
            for q, a, c in zip(questions, answers, contexts)
        ],
    }


if __name__ == "__main__":
    out = run_evaluation()
    print(json.dumps(out, indent=2))
