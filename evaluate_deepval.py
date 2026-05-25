"""
evaluate_deepval.py
------------
Evaluation module for the CVE RAG system using the DeepVal library.

This implementation evaluates the RAG pipeline using the 4 core RAGAS metrics:

1. Context Precision  - Are retrieved chunks relevant?
2. Context Recall     - Does retrieved context contain enough information?
3. Faithfulness       - Is the answer grounded in retrieved context?
4. Answer Relevancy   - Does the answer properly address the question?

Requirements
------------
pip install deepval>=4.0.0

Environment Variables
---------------------
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2:1b
"""
import os
import logging
import json
from typing import List

import pandas as pd

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)
from deepeval.models import OllamaModel
from deepeval.models import GeminiModel

from retriever import CVERetriever
from generator import CVEGenerator

from dotenv import load_dotenv
import argparse

load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
REUSE_DATASET = True
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_RAGAS_MODEL", "llama3.2:1b")
EVAL_DATASET_PATH = os.getenv("EVAL_DATASET_PATH", "dataset.json")
EVAL_OUTPUT_PATH = os.getenv("EVAL_OUTPUT_PATH", "evaluation_results.json")

USE_GEMINI = os.getenv("USE_GEMINI").lower() == 'true'
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL")
# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

log = logging.getLogger(__name__)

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
):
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

    return rows



def run_evaluation(
    queries: List[str] = EVAL_QUERIES,
    reuse_dataset: bool = REUSE_DATASET,
    top_k: int = 3,
    output_file: str = EVAL_OUTPUT_PATH,
):
    """
    Runs RAGAS evaluation on the CVE RAG system using the OpenAI-compatible
    Ollama API, as recommended by the current RAGAS documentation.

    The OpenAI client is pointed at the local Ollama /v1 endpoint, which
    exposes a fully OpenAI-compatible interface for both chat completions
    and embeddings.
    """

    # -----------------------------
    # LLM Judge
    # -----------------------------
    if USE_GEMINI:
        judge_model = GeminiModel(
            model=GOOGLE_MODEL,
            api_key=GOOGLE_API_KEY,
            temperature=0
        )
    else:
        judge_model = OllamaModel(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.0,
        )


    # -----------------------------
    # Metrics
    # -----------------------------
    metrics = [
        AnswerRelevancyMetric(model=judge_model, async_mode=False),
        FaithfulnessMetric(model=judge_model, async_mode=False),
        ContextualPrecisionMetric(model=judge_model, async_mode=False),
        ContextualRecallMetric(model=judge_model, async_mode=False),
    ]


    # -----------------------------
    # Build dataset
    # -----------------------------
    if reuse_dataset:
        log.info(f"Reusing Dataset: {EVAL_DATASET_PATH}")
        with open(EVAL_DATASET_PATH, 'r', encoding="utf-8") as file:
            dataset = json.load(file)
        dataset
    else:
        log.info("Generating new dataset")
        dataset = build_ragas_dataset(
            queries=queries,
            top_k=top_k,
        )

        with open("dataset.json", "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        log.info(f"Saved dataset in `dataset.json`")




    # -----------------------------
    # Convert to test cases
    # -----------------------------
    test_cases = [
        LLMTestCase(
            input=row["question"],
            actual_output=row["answer"],
            retrieval_context=row["contexts"],
            expected_output=row.get("ground_truth", "")
        )
        for row in dataset
    ]


    # -----------------------------
    # Run evaluation
    # -----------------------------
    results = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
    )

    # ── Convert results ───────────────────────────────────────────────────────
    result_df = []
    for testres in results.test_results:
        result = {
            metric.name.replace(' ', '_').lower(): metric.score
            for metric in testres.metrics_data
        }
        result['user_input'] = testres.input
        result_df.append(result)

    result_df = pd.DataFrame(result_df)

    print(result_df)

    # Aggregate scores
    aggregate_scores = {
        metric: float(result_df[metric].mean())
        for metric in [
            "contextual_precision",
            "contextual_recall",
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
            f"{row['contextual_precision']:>10.3f} "
            f"{row['contextual_recall']:>11.3f} "
            f"{row['faithfulness']:>8.3f} "
            f"{row['answer_relevancy']:>9.3f} "
            f"{row['user_input'][:40]}"
        )

    print("─" * 80)

    print(
        f"{'AVG':<3} "
        f"{aggregate_scores['contextual_precision']:>10.3f} "
        f"{aggregate_scores['contextual_recall']:>11.3f} "
        f"{aggregate_scores['faithfulness']:>8.3f} "
        f"{aggregate_scores['answer_relevancy']:>9.3f}"
    )

    print("═" * 80 + "\n")

    return result_df

# ──────────────────────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Set up argument parsing
    parser = argparse.ArgumentParser(description="Run script with a specific environment.")
    parser.add_argument(
        "--env", 
        type=str, 
        default=None, 
        help="Environment to load (e.g., dev, prod)"
    )
    args = parser.parse_args()

    if args.env is not None:
        # 2. Map argument to a file path
        env_file = f".env.{args.env}"

        # 3. Load the specific .env file
        # override=True ensures .env variables replace existing system variables if needed
        if os.path.exists(env_file):
            load_dotenv(dotenv_path=env_file, override=True)
            print(f"Loaded configuration from {env_file}")
        else:
            print(f"Warning: {env_file} not found. Using default system environment.")


    run_evaluation()