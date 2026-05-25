"""
retriever.py - FAISS-backed semantic retrieval for the CVE RAG system.

Loads the pre-built index and metadata produced by ingest.py, then exposes a
simple `retrieve(query, top_k)` interface used by both rag.py and evaluate.py.
"""

import json
import logging
import os
from typing import List, Dict, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

# Defaults (can be overridden via environment variables for flexibility)
INDEX_FILE     = os.getenv("INDEX_FILE",     "index/cve.faiss")
META_FILE      = os.getenv("META_FILE",      "index/cve_meta.json")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


class CVERetriever:
    """
    Wraps a FAISS index and a SentenceTransformer model to perform
    dense nearest-neighbour retrieval over CVE records.

    Parameters
    ----------
    index_file : str
        Path to the FAISS index written by ingest.py.
    meta_file : str
        Path to the JSON metadata file written by ingest.py.
    model_name : str
        HuggingFace model identifier for the embedding model.
    """

    def __init__(
        self,
        index_file: str = INDEX_FILE,
        meta_file: str  = META_FILE,
        model_name: str = EMBEDDING_MODEL,
    ):
        log.info("Loading FAISS index from '%s'…", index_file)
        self.index = faiss.read_index(index_file)
        log.info("Index loaded – %d vectors.", self.index.ntotal)

        log.info("Loading metadata from '%s'…", meta_file)
        with open(meta_file, "r", encoding="utf-8") as f:
            self.metadata: List[Dict[str, Any]] = json.load(f)
        assert len(self.metadata) == self.index.ntotal, (
            "Metadata length doesn't match index size – did you re-run ingest.py?"
        )

        log.info("Loading embedding model '%s'…", model_name)
        self.model = SentenceTransformer(model_name)
        log.info("Retriever ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Return the *top_k* most relevant CVE records for *query*.

        Each result is a dict with keys:
            rank      – 1-based rank
            score     – cosine similarity (higher = more relevant)
            cve_id    – e.g. "CVE-2021-44228"
            snippet   – short preview of the record
            full      – complete record text (used as context by the LLM)
        """
        vec = self._embed(query)
        scores, indices = self.index.search(vec, top_k)

        results = []
        for rank, (idx, score) in enumerate(
            zip(indices[0].tolist(), scores[0].tolist()), start=1
        ):
            if idx == -1:          # FAISS returns -1 for padding slots
                continue
            meta = self.metadata[idx]
            results.append({
                "rank":    rank,
                "score":   round(float(score), 4),
                "cve_id":  meta.get("cve_id", "unknown"),
                "snippet": meta.get("snippet", ""),
                "full":    meta.get("full", ""),
            })
        return results

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _embed(self, text: str) -> np.ndarray:
        """Encode a single string into a normalised float32 row vector."""
        vec = self.model.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        return vec   # shape: (1, dim)
