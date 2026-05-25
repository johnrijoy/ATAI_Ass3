"""
generator.py - Ollama Python SDK-backed guideline generator for the CVE RAG system.

Uses the official Ollama Python library instead of raw REST requests.
"""

import logging
import os
from typing import List, Dict, Any

from ollama import Client
from ollama import ResponseError

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

# ── Configuration (override via env vars) ─────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_TEMP = float(os.getenv("OLLAMA_TEMP", '0.2'))

# ── Prompt template ───────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a senior cybersecurity analyst specialising in \
vulnerability management and incident response.
Your role is to interpret CVE records and produce clear, actionable \
security guidelines for IT practitioners.

Guidelines MUST:
1. Be grounded strictly in the provided context – do not invent details.
2. Be numbered and concise (≤ 3 sentences per guideline).
3. Cover:
   (a) immediate mitigation,
   (b) detection / monitoring,
   (c) longer-term remediation.
4. Cite the CVE ID(s) referenced when relevant.
"""

USER_TEMPLATE = """\
## Retrieved CVE Context
{context}

---

## Practitioner Query
{query}

---

Produce exactly 3 actionable security guidelines based solely on the context above.

Format each as:
**Guideline N – <short title>**: <explanation>
"""


class CVEGenerator:
    """
    Generates security guidelines from retrieved CVE context using Ollama.

    Parameters
    ----------
    base_url : str
        URL of the running Ollama server.
    model : str
        Ollama model name.
    """

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model

        self.client = Client(host=self.base_url)

        self._verify_connection()

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        max_tokens: int = 512,
    ) -> str:
        """
        Generate security guidelines from retrieved CVE documents.

        Parameters
        ----------
        query : str
            User's cybersecurity question.
        retrieved_docs : list[dict]
            Retrieved CVE chunks/documents.
        max_tokens : int
            Maximum number of generated tokens.

        Returns
        -------
        str
            Generated guideline response.
        """
        context = self._format_context(retrieved_docs)

        user_prompt = USER_TEMPLATE.format(
            context=context,
            query=query,
        )

        return self._call_ollama(
            user_prompt=user_prompt,
            max_tokens=max_tokens,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _format_context(self, docs: List[Dict[str, Any]]) -> str:
        """Format retrieved documents into a structured context block."""
        parts = []

        for doc in docs:
            cve_id = doc.get("cve_id", "unknown")
            score = doc.get("score", 0.0)
            content = doc.get("full", "")[:1500]

            parts.append(
                f"### [{doc['rank']}] {cve_id} "
                f"(similarity={score:.4f})\n"
                f"{content}"
            )

        return "\n\n".join(parts)

    def _call_ollama(
        self,
        user_prompt: str,
        max_tokens: int,
    ) -> str:
        """
        Call Ollama using the official Python SDK.
        """
        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    },
                ],
                options={
                    "num_predict": max_tokens,
                    "temperature": OLLAMA_TEMP,
                },
            )

            return response["message"]["content"].strip()

        except ResponseError as exc:
            raise RuntimeError(
                f"Ollama API error: {exc.error}"
            ) from exc

        except Exception as exc:
            raise RuntimeError(
                f"Failed to connect to Ollama at {self.base_url}. "
                "Ensure Ollama is running with `ollama serve`."
            ) from exc

    def _verify_connection(self):
        """
        Verify Ollama server availability and model existence.
        """
        try:
            models_response = self.client.list()

            models = [
                model["model"]
                for model in models_response.get("models", [])
            ]

            if self.model not in models and not any(
                m.startswith(self.model.split(":")[0])
                for m in models
            ):
                log.warning(
                    "Model '%s' not found. "
                    "Run `ollama pull %s` first.",
                    self.model,
                    self.model,
                )
            else:
                log.info(
                    "Ollama model '%s' is available.",
                    self.model,
                )

        except Exception:
            log.exception("An error occured while verifying model")


# ── Example usage ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    generator = CVEGenerator(
        model=OLLAMA_MODEL,
    )

    sample_docs = [
        {
            "rank": 1,
            "cve_id": "CVE-2025-1234",
            "score": 0.92,
            "full": (
                "Remote code execution vulnerability in Apache service "
                "allowing unauthenticated attackers to execute arbitrary code."
            ),
        }
    ]

    query = "How should we respond to this vulnerability?"

    response = generator.generate(
        query=query,
        retrieved_docs=sample_docs,
    )

    print("\n=== Generated Guidelines ===\n")
    print(response)