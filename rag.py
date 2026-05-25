"""
rag.py - End-to-end RAG pipeline for CVE security guideline generation.

Usage (interactive):
    python rag.py

Usage (programmatic):
    from rag import RAGPipeline
    pipeline = RAGPipeline()
    result = pipeline.query("How should we handle XSS vulnerabilities in a mid-sized enterprise?")
    print(result["answer"])
"""

import json
import logging
import sys

from retriever import CVERetriever
from generator import CVEGenerator

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


class RAGPipeline:
    """
    Orchestrates retrieval → generation for arbitrary CVE-related queries.

    Parameters
    ----------
    top_k : int
        Number of CVE records to retrieve per query.
    """

    def __init__(self, top_k: int = 3):
        self.top_k     = top_k
        self.retriever = CVERetriever()
        self.generator = CVEGenerator()

    def query(self, question: str) -> dict:
        """
        Run the full RAG pipeline for *question*.

        Returns
        -------
        dict with keys:
            question   – original query
            docs       – list of retrieved document dicts
            answer     – generated guideline text
        """
        log.info("Retrieving top-%d docs for query: %r", self.top_k, question)
        docs = self.retriever.retrieve(question, top_k=self.top_k)

        if not docs:
            return {
                "question": question,
                "docs":     [],
                "answer":   "No relevant CVE records found in the index.",
            }

        log.info("Generating guidelines with Ollama…")
        answer = self.generator.generate(question, docs)

        return {
            "question": question,
            "docs":     docs,
            "answer":   answer,
        }

    def pretty_print(self, result: dict):
        """Print a result dict in a human-readable format."""
        print("\n" + "═" * 70)
        print(f"QUERY: {result['question']}")
        print("─" * 70)
        print("RETRIEVED CONTEXT:")
        for doc in result["docs"]:
            print(
                f"  [{doc['rank']}] {doc['cve_id']}  "
                f"(score={doc['score']:.4f})\n"
                f"      {doc['snippet'][:150]}…"
            )
        print("─" * 70)
        print("GENERATED GUIDELINES:")
        print(result["answer"])
        print("═" * 70 + "\n")


# ── CLI entry-point ───────────────────────────────────────────────────────────

def main():

    pipeline = RAGPipeline(top_k=3)

    # Default demo queries if run without arguments
    demo_queries = [
        "How should we handle XSS vulnerabilities in a mid-sized enterprise?",
        "What are the remediation steps for SQL injection CVEs?",
        "How do we detect and mitigate privilege escalation vulnerabilities?",
    ]

    if len(sys.argv) > 1:
        # Accept a query directly from the command line
        questions = [" ".join(sys.argv[1:])]
    else:
        print("No query provided – running demo queries.\n")
        questions = demo_queries

    all_results = []
    for q in questions:
        result = pipeline.query(q)
        pipeline.pretty_print(result)
        all_results.append(result)

    # Optionally save results to JSON for downstream evaluation
    out_path = "results.json"
    # Trim 'full' field to keep file small
    slim = []
    for r in all_results:
        slim.append({
            "question": r["question"],
            "docs": r["docs"],
            "answer": r["answer"],
        })
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(slim, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
