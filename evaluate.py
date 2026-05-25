"""
evaluate.py
------------
Evaluation module for the CVE RAG system using the RAGAS library.

This implementation evaluates the RAG pipeline using the 4 core RAGAS metrics:

1. Context Precision  - Are retrieved chunks relevant?
2. Context Recall     - Does retrieved context contain enough information?
3. Faithfulness       - Is the answer grounded in retrieved context?
4. Answer Relevancy   - Does the answer properly address the question?

Requirements
------------
pip install ragas datasets pandas openai

Environment Variables
---------------------
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3
OLLAMA_EMBED_MODEL=nomic-embed-text
"""

import json
import logging
import os
from typing import List

import pandas as pd
from datasets import Dataset

from openai import OpenAI

from ragas import evaluate
from ragas.llms import llm_factory
from ragas.embeddings import OpenAIEmbeddings
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)

from retriever import CVERetriever
from generator import CVEGenerator

from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
REUSE_DATASET = True
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_RAGAS_MODEL", "llama3.2:1b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_RAGAS_EMBED_MODEL", "nomic-embed-text")

# ──────────────────────────────────────────────────────────────────────────────
# Evaluation Queries
# ──────────────────────────────────────────────────────────────────────────────

EVAL_QUERIES = [
    "How should we handle XSS (cross-site scripting) vulnerabilities?",
    "What are the mitigation steps for SQL injection vulnerabilities?",
    "How do we detect and respond to privilege escalation attacks?",
    "What patches address remote code execution CVEs in web servers?",
    "How should we handle buffer overflow vulnerabilities in enterprise software?",
    "What are the best practices for mitigating CSRF vulnerabilities?",
    "How do we respond to a zero-day exploit targeting our applications?",
    "What are the remediation steps for authentication bypass vulnerabilities?",
    "How should we handle man-in-the-middle attack vulnerabilities?",
    "What configurations reduce exposure to denial-of-service CVEs?",
]

# ──────────────────────────────────────────────────────────────────────────────
# Build Evaluation Dataset
# ──────────────────────────────────────────────────────────────────────────────

def build_ragas_dataset(
    queries: List[str],
    top_k: int = 3,
) -> Dataset:
    """
    Builds a RAGAS-compatible evaluation dataset.

    Required RAGAS fields:
    - question
    - answer
    - contexts
    - ground_truth
    """

    retriever = CVERetriever()
    generator = CVEGenerator()

    rows = []

    for i, query in enumerate(queries, start=1):

        log.info("[%d/%d] Processing query: %s", i, len(queries), query)

        # ── Retrieve documents ────────────────────────────────────────────────

        docs = retriever.retrieve(query, top_k=top_k)

        contexts = [
            d.get("full", "")
            for d in docs
            if d.get("full")
        ]

        # ── Generate answer ───────────────────────────────────────────────────

        answer = (
            generator.generate(query, docs)
            if docs
            else "No context retrieved."
        )

        # ── Ground truth ──────────────────────────────────────────────────────
        #
        # RAGAS context_recall requires a ground_truth field.
        #
        # Since this is a reference-free setup, we approximate the ground truth
        # using retrieved evidence.
        #
        # For production evaluation, replace this with manually curated answers.
        #

        ground_truth = "\n".join(contexts[:2]) if contexts else ""

        rows.append(
            {
                "question": query,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": ground_truth,
            }
        )

    with open("dataset.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    df = pd.DataFrame(rows)

    return Dataset.from_pandas(df)

# ──────────────────────────────────────────────────────────────────────────────
# Main Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def run_evaluation(
    queries: List[str] = EVAL_QUERIES,
    top_k: int = 3,
    output_file: str = "evaluation_results.json",
):
    """
    Runs RAGAS evaluation on the CVE RAG system using the OpenAI-compatible
    Ollama API, as recommended by the current RAGAS documentation.

    The OpenAI client is pointed at the local Ollama /v1 endpoint, which
    exposes a fully OpenAI-compatible interface for both chat completions
    and embeddings.
    """

    ollama_v1_url = f"{OLLAMA_BASE_URL.rstrip('/')}/v1"

    # ── LLM via openai + llm_factory ─────────────────────────────────────────
    #
    # Ollama exposes an OpenAI-compatible API at /v1. We create a standard
    # openai.OpenAI client pointed at that endpoint, then pass it to
    # ragas.llms.llm_factory with provider="openai".
    # This uses the Instructor adapter for structured outputs (recommended).
    #

    log.info(f"Initializing Ollama LLM [{OLLAMA_MODEL}] via OpenAI-compatible API...")

    openai_client = OpenAI(
        api_key="ollama",          # Ollama doesn't validate the key
        base_url=ollama_v1_url,
    )

    llm = llm_factory(
        OLLAMA_MODEL,
        provider="openai",
        client=openai_client,
        temperature=0,
    )

    # ── Embeddings via embedding_factory ──────────────────────────────────────
    #
    # embedding_factory with provider="openai" accepts a custom openai.OpenAI
    # client. Since openai_client is already pointed at the Ollama /v1 endpoint,
    # this routes all embedding calls through Ollama with no extra dependencies.
    #

    log.info("Initializing Ollama embeddings via OpenAI-compatible API...")

    embeddings = OpenAIEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        client=openai_client,
    )

    # ── Build dataset ─────────────────────────────────────────────────────────
    if REUSE_DATASET:
        with open('dataset.json', 'r', encoding="utf-8") as file:
            dataset_rows = json.load(file)
        dataset = Dataset.from_pandas(pd.DataFrame(dataset_rows))
    else:
        dataset = build_ragas_dataset(
            queries=queries,
            top_k=top_k,
        )

    log.info("Running RAGAS evaluation...")

    # ── RAGAS evaluation ──────────────────────────────────────────────────────

    result = evaluate(
        dataset=dataset,
        metrics=[ 
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        llm=llm,
        embeddings=embeddings
    )

    # ── Convert results ───────────────────────────────────────────────────────

    result_df = result.to_pandas()

    # Aggregate scores
    aggregate_scores = {
        metric: float(result_df[metric].mean())
        for metric in [
            "context_precision",
            "context_recall",
            "faithfulness",
            "answer_relevancy",
        ]
    }

    # ── Save results ──────────────────────────────────────────────────────────

    output = {
        "aggregate": aggregate_scores,
        "per_query": result_df.to_dict(orient="records"),
    }

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    log.info("Evaluation results saved → %s", output_file)

    # ── Print summary table ───────────────────────────────────────────────────

    print("\n" + "═" * 80)
    print("RAGAS EVALUATION SUMMARY")
    print("─" * 80)

    header = (
        f"{'#':<3} "
        f"{'Ctx Prec':>10} "
        f"{'Ctx Recall':>11} "
        f"{'Faith':>8} "
        f"{'Ans Rel':>9} "
        f"Query"
    )

    print(header)
    print("─" * 80)

    for idx, row in result_df.iterrows():

        print(
            f"{idx + 1:<3} "
            f"{row['context_precision']:>10.3f} "
            f"{row['context_recall']:>11.3f} "
            f"{row['faithfulness']:>8.3f} "
            f"{row['answer_relevancy']:>9.3f} "
            f"{row['user_input'][:40]}"
        )

    print("─" * 80)

    print(
        f"{'AVG':<3} "
        f"{aggregate_scores['context_precision']:>10.3f} "
        f"{aggregate_scores['context_recall']:>11.3f} "
        f"{aggregate_scores['faithfulness']:>8.3f} "
        f"{aggregate_scores['answer_relevancy']:>9.3f}"
    )

    print("═" * 80 + "\n")

    return result_df

# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_evaluation()