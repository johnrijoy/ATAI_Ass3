"""
ingest.py - Data ingestion pipeline for CVE RAG system.

Loads the HuggingFace CVE dataset, chunks and cleans records,
generates embeddings with SentenceTransformer, and persists a
FAISS index plus metadata to disk for later retrieval.
"""

import json
import logging
import os
import re

import faiss
import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ── Configuration ────────────────────────────────────────────────────────────
DATASET_NAME = "AlicanKiraz0/All-CVE-Records-Training-Dataset"
DATASET_SPLIT = "train"
# How many dataset rows to load. Set to None to load everything (slow/large).
MAX_RECORDS = 300_000

# Embedding model: all-MiniLM-L6-v2 is fast, memory-efficient, and strong on
# technical / short-paragraph retrieval tasks – a good fit for CVE descriptions.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_DIR = "index"          # directory where artefacts are saved
get_index_meta_file_paths = lambda index_dir: (os.path.join(index_dir, "cve.faiss"), os.path.join(index_dir, "cve_meta.json"))

BATCH_SIZE = 256             # sentences encoded per batch

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_text(row: dict) -> str:
    """
    Combine the Assistant's structured answer into a single searchable string.
    We keep all sections (metadata, description, affected products, references)
    because practitioners may query on CVE ID, vendor, or vulnerability type.
    """
    return row.get("Assistant", "").strip()


def extract_cve_id(text: str) -> str:
    """Pull the first CVE-YYYY-NNNNN found in the text, or return empty."""
    m = re.search(r"CVE-\d{4}-\d+", text)
    return m.group(0) if m else ""


def build_metadata(text: str) -> dict:
    """
    Lightweight metadata stored alongside each vector so we can reconstruct
    a human-readable result at query time without re-loading the full dataset.
    """
    return {
        "cve_id":  extract_cve_id(text),
        "snippet": text[:400],   # first ~400 chars as a preview
        "full":    text,
    }


# ── Main pipeline ─────────────────────────────────────────────────────────────

def ingest(max_records=MAX_RECORDS, index_dir = INDEX_DIR, embedding_model=EMBEDDING_MODEL, batch_size=BATCH_SIZE):
    os.makedirs(index_dir, exist_ok=True)

    # 1. Load dataset ────────────────────────────────────────────────────────
    log.info("Loading dataset '%s' (split=%s, max=%s rows)…",
             DATASET_NAME, DATASET_SPLIT, max_records)
    ds = load_dataset(DATASET_NAME, split=DATASET_SPLIT,
                      streaming=False, trust_remote_code=True)
    if max_records:
        ds = ds.select(range(min(max_records, len(ds))))
    log.info("Loaded %d records.", len(ds))

    # 2. Extract & clean texts ───────────────────────────────────────────────
    log.info("Extracting and cleaning texts…")
    texts   = []
    metadatas = []
    for row in tqdm(ds, desc="Processing rows"):
        text = extract_text(row)
        if not text:
            continue
        texts.append(text)
        metadatas.append(build_metadata(text))
    log.info("Retained %d non-empty records.", len(texts))

    # 3. Encode with SentenceTransformer ─────────────────────────────────────
    log.info("Loading embedding model '%s'…", EMBEDDING_MODEL)
    model = SentenceTransformer(EMBEDDING_MODEL)

    log.info("Encoding %d documents (batch_size=%d)…", len(texts), BATCH_SIZE)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,   # cosine similarity via inner-product
        convert_to_numpy=True,
    )
    embeddings = embeddings.astype(np.float32)
    log.info("Embedding matrix shape: %s", embeddings.shape)

    # 4. Build FAISS index ───────────────────────────────────────────────────
    dim = embeddings.shape[1]
    # IndexFlatIP  →  exact inner-product search on L2-normalised vectors
    #               = exact cosine similarity; no training required.
    log.info("Building FAISS IndexFlatIP (dim=%d)…", dim)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    log.info("FAISS index contains %d vectors.", index.ntotal)

    # 5. Persist artefacts ───────────────────────────────────────────────────
    index_file, meta_file = get_index_meta_file_paths(index_dir)

    faiss.write_index(index, index_file)
    log.info("FAISS index saved → %s", index_file)

    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadatas, f, ensure_ascii=False)
    log.info("Metadata saved   → %s", meta_file)

    log.info("Ingestion complete.")


if __name__ == "__main__":
    ingest()
