#!/usr/bin/env python3
"""
cli.py – Click-based command-line interface for the CVE RAG system.

Commands
────────
  ingest      Build (or rebuild) the FAISS index from the HuggingFace dataset.
  retrieve    Run retrieval only for a given query and print top-k results.
  generate    Run generation only from an ad-hoc context string (no index needed).
  query       Full RAG pipeline: retrieve → generate for a single query.
  chat        Interactive real-time RAG REPL with streaming-style output.
  evaluate    Run the RAGAS-style evaluation suite over N queries.
  info        Show current index / model / Ollama status.

Examples
────────
  python cli.py ingest --max-records 10000
  python cli.py retrieve "SQL injection mitigation" --top-k 5
  python cli.py query "How do we handle XSS in a mid-sized enterprise?"
  python cli.py query "RCE in Apache" --top-k 5 --model llama3 --json
  python cli.py chat
  python cli.py evaluate --queries-file my_queries.txt --output results.json
  python cli.py info
"""

import json
import logging
import os
import sys
import textwrap
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

import click

load_dotenv()

# ── Logging setup ─────────────────────────────────────────────────────────────
# Suppress noisy library logs unless --verbose is passed.
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ── Shared style helpers ──────────────────────────────────────────────────────
DIVIDER      = "─" * 70
THICK_DIVIDER = "═" * 70

def _echo_header(title: str):
    click.echo(f"\n{THICK_DIVIDER}")
    click.secho(f"  {title}", bold=True)
    click.echo(THICK_DIVIDER)

def _echo_section(title: str):
    click.echo(f"\n{DIVIDER}")
    click.secho(f"  {title}", fg="cyan", bold=True)
    click.echo(DIVIDER)

def _echo_success(msg: str):
    click.secho(f"✔  {msg}", fg="green")

def _echo_warn(msg: str):
    click.secho(f"⚠  {msg}", fg="yellow")

def _echo_error(msg: str):
    click.secho(f"✖  {msg}", fg="red", err=True)

def _wrap(text: str, width: int = 66, indent: str = "  ") -> str:
    return textwrap.fill(text, width=width, initial_indent=indent,
                         subsequent_indent=indent)


# ── Shared Click options (reused across commands) ─────────────────────────────
_index_dir_option = click.option(
    "--index-dir", default="index", show_default=True,
    help="Directory containing cve.faiss and cve_meta.json.",
)
_model_option = click.option(
    "--model", default=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
    help="Ollama model name (overrides OLLAMA_MODEL env var). E.g. mistral, llama3.",
)
_top_k_option = click.option(
    "--top-k", default=3, show_default=True,
    help="Number of CVE records to retrieve.",
)
_json_option = click.option(
    "--json", "as_json", is_flag=True, default=False,
    help="Output results as JSON instead of pretty text.",
)
_verbose_option = click.option(
    "-v", "--verbose", is_flag=True, default=False,
    help="Enable verbose logging.",
)


# ── CLI group ─────────────────────────────────────────────────────────────────

@click.group()
@click.version_option("1.0.0", prog_name="cve-rag")
def cli():
    """
    \b
    CVE-RAG  –  Retrieval-Augmented Generation for CVE Security Guidelines
    ────────────────────────────────────────────────────────────────────────
    Run `cve-rag COMMAND --help` for details on each command.
    """


# ── ingest ────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--max-records", default=5000, show_default=True, type=int,
              help="Maximum number of CVE records to index. 0 = all.")
@click.option("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2",
              show_default=True, help="SentenceTransformer model for embeddings.")
@click.option("--batch-size", default=256, show_default=True, type=int,
              help="Encoding batch size.")
@_index_dir_option
@_verbose_option
def ingest(max_records, embedding_model, batch_size,
           index_dir, verbose):
    """Build (or rebuild) the FAISS vector index from the HuggingFace dataset."""
    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    # Lazy import so CLI loads fast even without all deps installed.
    try:
        import faiss
        import numpy as np
        import re
        from datasets import load_dataset
        from sentence_transformers import SentenceTransformer
        from tqdm import tqdm
        from ingest import extract_text, build_metadata
        from ingest import DATASET_NAME, DATASET_SPLIT
    except ImportError as e:
        _echo_error(f"Missing dependency: {e}. Run `pip install -r requirements.txt`.")
        sys.exit(1)

    _echo_header("CVE-RAG › Ingest")
    click.echo(f"  Dataset        : {DATASET_NAME}")
    click.echo(f"  Split          : {DATASET_SPLIT}")
    click.echo(f"  Max records    : {max_records or 'ALL'}")
    click.echo(f"  Embedding model: {embedding_model}")
    click.echo(f"  Index dir      : {index_dir}")
    click.echo()

    os.makedirs(index_dir, exist_ok=True)
    index_file = os.path.join(index_dir, "cve.faiss")
    meta_file  = os.path.join(index_dir, "cve_meta.json")

    # 1. Load dataset
    with click.progressbar(length=1, label="Loading dataset") as bar:
        ds = load_dataset(DATASET_NAME, split=DATASET_SPLIT,
                          streaming=False, trust_remote_code=True)
        if max_records:
            ds = ds.select(range(min(max_records, len(ds))))
        bar.update(1)
    _echo_success(f"Loaded {len(ds):,} records.")

    # 2. Extract texts
    texts, metas = [], []
    for row in ds:
        t = extract_text(row)
        if t:
            texts.append(t)
            metas.append(build_metadata(t))
    _echo_success(f"Retained {len(texts):,} non-empty records.")

    # 3. Encode
    click.secho("\n  Encoding embeddings…", fg="cyan")
    model = SentenceTransformer(embedding_model)
    embeddings = model.encode(
        texts, batch_size=batch_size, show_progress_bar=True,
        normalize_embeddings=True, convert_to_numpy=True,
    ).astype(np.float32)

    # 4. FAISS index
    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, index_file)
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metas, f, ensure_ascii=False)

    _echo_success(f"FAISS index  → {index_file}  ({index.ntotal:,} vectors, dim={dim})")
    _echo_success(f"Metadata     → {meta_file}")
    click.echo()


# ── retrieve ──────────────────────────────────────────────────────────────────

@cli.command()
@click.argument("query")
@_top_k_option
@_index_dir_option
@_json_option
@_verbose_option
def retrieve(query, top_k, index_dir, as_json, verbose):
    """
    Run retrieval only and print the top-K matching CVE records.

    \b
    QUERY  Natural-language query string (quote if it contains spaces).

    \b
    Examples:
      python cli.py retrieve "XSS in web applications"
      python cli.py retrieve "privilege escalation linux" --top-k 5 --json
    """
    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    try:
        from retriever import CVERetriever
    except ImportError as e:
        _echo_error(str(e))
        sys.exit(1)

    index_file = os.path.join(index_dir, "cve.faiss")
    meta_file  = os.path.join(index_dir, "cve_meta.json")

    if not Path(index_file).exists():
        _echo_error(f"Index not found at '{index_file}'. Run `cve-rag ingest` first.")
        sys.exit(1)

    retriever = CVERetriever(index_file=index_file, meta_file=meta_file)

    t0   = time.perf_counter()
    docs = retriever.retrieve(query, top_k=top_k)
    elapsed = time.perf_counter() - t0

    if as_json:
        click.echo(json.dumps({"query": query, "elapsed_ms": round(elapsed * 1000, 1),
                               "results": docs}, indent=2))
        return

    _echo_header(f"CVE-RAG › Retrieve  (top-{top_k})")
    click.secho(f"  Query   : {query}", bold=True)
    click.secho(f"  Elapsed : {elapsed * 1000:.1f} ms", fg="bright_black")

    for doc in docs:
        _echo_section(f"[{doc['rank']}] {doc['cve_id']}  —  score={doc['score']:.4f}")
        click.echo(_wrap(doc["snippet"][:300]))

    click.echo()


# ── generate ──────────────────────────────────────────────────────────────────

@cli.command()
@click.argument("query")
@click.option("--context", "-c", required=True,
              help="Raw context string to pass to the LLM (use @file.txt to read from file).")
@_model_option
@_json_option
@_verbose_option
def generate(query, context, model, as_json, verbose):
    """
    Run generation only using a manually supplied context (no index required).

    \b
    QUERY    The practitioner question to answer.

    \b
    The --context value can be a plain string or a path prefixed with '@':
      --context "XSS allows injection of arbitrary script..."
      --context @context.txt

    \b
    Examples:
      python cli.py generate "How to patch XSS?" --context "XSS in MantisBT..."
      python cli.py generate "Remediation steps?" --context @cve_text.txt --model llama3
    """
    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    # Support @file.txt syntax
    if context.startswith("@"):
        path = context[1:]
        try:
            context = Path(path).read_text(encoding="utf-8")
        except FileNotFoundError:
            _echo_error(f"Context file not found: {path}")
            sys.exit(1)

    if model:
        os.environ["OLLAMA_MODEL"] = model

    try:
        from generator import CVEGenerator
    except ImportError as e:
        _echo_error(str(e))
        sys.exit(1)

    gen = CVEGenerator()
    # Build a synthetic "doc" so generator.generate() works
    fake_docs = [{"rank": 1, "cve_id": "user-supplied", "score": 1.0,
                  "snippet": context[:200], "full": context}]

    t0     = time.perf_counter()
    answer = gen.generate(query, fake_docs)
    elapsed = time.perf_counter() - t0

    if as_json:
        click.echo(json.dumps({"query": query, "answer": answer,
                               "elapsed_s": round(elapsed, 2)}, indent=2))
        return

    _echo_header("CVE-RAG › Generate")
    click.secho(f"  Query   : {query}", bold=True)
    click.secho(f"  Elapsed : {elapsed:.1f} s", fg="bright_black")
    _echo_section("Generated Guidelines")
    click.echo(_wrap(answer, width=68))
    click.echo()


# ── query (full pipeline) ─────────────────────────────────────────────────────

@cli.command()
@click.argument("query")
@_top_k_option
@_index_dir_option
@_model_option
@_json_option
@_verbose_option
def query(query, top_k, index_dir, model, as_json, verbose):
    """
    Run the full RAG pipeline (retrieve → generate) for a single query.

    \b
    QUERY  Your security / CVE question (quote if it contains spaces).

    \b
    Examples:
      python cli.py query "How should we handle XSS in a mid-sized enterprise?"
      python cli.py query "RCE in Apache web server" --top-k 5 --model llama3
      python cli.py query "SQL injection mitigation" --json
    """
    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    if model:
        os.environ["OLLAMA_MODEL"] = model

    index_file = os.path.join(index_dir, "cve.faiss")
    meta_file  = os.path.join(index_dir, "cve_meta.json")

    if not Path(index_file).exists():
        _echo_error(f"Index not found at '{index_file}'. Run `cve-rag ingest` first.")
        sys.exit(1)

    try:
        from retriever import CVERetriever
        from generator import CVEGenerator
    except ImportError as e:
        _echo_error(str(e))
        sys.exit(1)

    retriever = CVERetriever(index_file=index_file, meta_file=meta_file)
    generator = CVEGenerator()

    if not as_json:
        _echo_header("CVE-RAG › Query")
        click.secho(f"  {query}", bold=True)

    # Retrieval
    if not as_json:
        click.secho("\n  ⟳  Retrieving…", fg="cyan", nl=False)
    t0   = time.perf_counter()
    docs = retriever.retrieve(query, top_k=top_k)
    ret_ms = (time.perf_counter() - t0) * 1000
    if not as_json:
        click.secho(f"\r  ✔  Retrieved {len(docs)} docs in {ret_ms:.0f} ms", fg="green")

    # Generation
    if not as_json:
        click.secho("  ⟳  Generating guidelines…", fg="cyan", nl=False)
    t1     = time.perf_counter()
    answer = generator.generate(query, docs)
    gen_s  = time.perf_counter() - t1
    if not as_json:
        click.secho(f"\r  ✔  Generated in {gen_s:.1f} s              ", fg="green")

    if as_json:
        output = {
            "query":   query,
            "docs":    [{k: v for k, v in d.items() if k != "full"} for d in docs],
            "answer":  answer,
            "timings": {"retrieval_ms": round(ret_ms, 1), "generation_s": round(gen_s, 2)},
        }
        click.echo(json.dumps(output, indent=2))
        return

    # Pretty output
    _echo_section("Retrieved CVE Context")
    for doc in docs:
        click.secho(
            f"  [{doc['rank']}] {doc['cve_id']}  (score={doc['score']:.4f})",
            fg="yellow", bold=True,
        )
        click.echo(_wrap(doc["full"].split("Vulnerability Description")[1][:220]))

    _echo_section("Generated Security Guidelines")
    # Highlight **Guideline N** markers
    for line in answer.split("\n"):
        if line.strip().startswith("**Guideline"):
            click.secho(line, bold=True, fg="bright_white")
        else:
            click.echo(line)
    click.echo()


# ── chat (interactive REPL) ───────────────────────────────────────────────────

@cli.command()
@_top_k_option
@_index_dir_option
@_model_option
@_verbose_option
def chat(top_k, index_dir, model, verbose):
    """
    Start an interactive real-time RAG chat session.

    Runs a REPL where you can type security questions and receive
    generated guidelines in real-time. History is kept in the session
    so you can see previous queries. Type 'exit' or Ctrl-C to quit.

    \b
    Examples:
      python cli.py chat
      python cli.py chat --top-k 5 --model llama3
    """
    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    if model:
        os.environ["OLLAMA_MODEL"] = model

    index_file = os.path.join(index_dir, "cve.faiss")
    meta_file  = os.path.join(index_dir, "cve_meta.json")

    if not Path(index_file).exists():
        _echo_error(f"Index not found at '{index_file}'. Run `cve-rag ingest` first.")
        sys.exit(1)

    try:
        from retriever import CVERetriever
        from generator import CVEGenerator
    except ImportError as e:
        _echo_error(str(e))
        sys.exit(1)

    click.secho("\n  Loading models…", fg="cyan", nl=False)
    retriever = CVERetriever(index_file=index_file, meta_file=meta_file)
    generator = CVEGenerator()
    click.secho("\r  ✔  Models loaded. Ready.     ", fg="green")

    # Print welcome banner
    click.echo()
    click.echo(THICK_DIVIDER)
    click.secho("  CVE-RAG  Interactive Chat", bold=True, fg="bright_white")
    click.echo(f"  Model : {os.getenv('OLLAMA_MODEL', 'llama3.2:1b')}   "
               f"Top-K : {top_k}   "
               f"Index : {index_dir}")
    click.echo(THICK_DIVIDER)
    click.secho("  Type your security question and press Enter.", fg="bright_black")
    click.secho("  Commands: :top-k N  :model NAME  :history  :clear  exit / quit",
                fg="bright_black")
    click.echo(THICK_DIVIDER + "\n")

    history = []
    session_top_k = top_k

    while True:
        try:
            raw = click.prompt(click.style("You", fg="bright_cyan", bold=True),
                               prompt_suffix=" › ")
        except (EOFError, KeyboardInterrupt):
            click.echo("\n\nGoodbye.")
            break

        user_input = raw.strip()
        if not user_input:
            continue

        # ── In-session commands ────────────────────────────────────────────
        if user_input.lower() in ("exit", "quit", "q", ":q"):
            click.echo("\nGoodbye.")
            break

        if user_input.lower() in (":history", ":h"):
            if not history:
                click.secho("  (no history yet)", fg="bright_black")
            for i, h in enumerate(history, 1):
                click.secho(f"  [{i}] {h['query']}", fg="yellow")
            continue

        if user_input.lower() in (":clear", ":c"):
            history.clear()
            click.clear()
            _echo_success("Session history cleared.")
            continue

        if user_input.startswith(":top-k "):
            try:
                session_top_k = int(user_input.split()[1])
                _echo_success(f"Top-K set to {session_top_k}.")
            except (IndexError, ValueError):
                _echo_warn("Usage: :top-k <number>")
            continue

        if user_input.startswith(":model "):
            new_model = user_input.split(None, 1)[1].strip()
            os.environ["OLLAMA_MODEL"] = new_model
            try:
                generator = CVEGenerator()
                _echo_success(f"Model switched to '{new_model}'.")
            except Exception as e:
                _echo_warn(f"Could not switch model: {e}")
            continue

        # ── RAG pipeline ───────────────────────────────────────────────────
        click.echo()

        # Retrieval with spinner
        click.secho("  ⟳  Searching CVE index…", fg="cyan", nl=False)
        t0   = time.perf_counter()
        docs = retriever.retrieve(user_input, top_k=session_top_k)
        ret_ms = (time.perf_counter() - t0) * 1000
        click.secho(
            f"\r  ✔  Found {len(docs)} records in {ret_ms:.0f} ms",
            fg="green",
        )

        # Show retrieved CVE IDs inline
        ids = "  ".join(
            click.style(d["cve_id"], fg="yellow") + f" ({d['score']:.3f})"
            for d in docs
        )
        click.echo(f"     {ids}\n")

        # Generation with elapsed ticker
        click.secho("  ⟳  Generating guidelines…", fg="cyan", nl=False)
        t1 = time.perf_counter()
        try:
            answer = generator.generate(user_input, docs)
        except RuntimeError as e:
            click.secho(f"\r  ✖  {e}", fg="red")
            continue
        gen_s = time.perf_counter() - t1
        click.secho(
            f"\r  ✔  Done in {gen_s:.1f} s                    ",
            fg="green",
        )

        # Print answer with guideline highlighting
        click.echo()
        click.echo(DIVIDER)
        click.secho("  GUIDELINES", bold=True, fg="bright_white")
        click.echo(DIVIDER)
        for line in answer.split("\n"):
            stripped = line.strip()
            if stripped.startswith("**Guideline") or stripped.startswith("Guideline"):
                click.secho(line, bold=True, fg="bright_yellow")
            elif stripped.startswith("**"):
                click.secho(line, bold=True)
            else:
                click.echo(f"  {line}")
        click.echo(DIVIDER + "\n")

        history.append({
            "query":       user_input,
            "cve_ids":     [d["cve_id"] for d in docs],
            "answer":      answer,
            "retrieval_ms": round(ret_ms, 1),
            "generation_s": round(gen_s, 2),
        })


# ── evaluate ──────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--queries-file", default=None, type=click.Path(exists=True),
              help="Path to a plain-text file with one query per line. "
                   "Defaults to the 10 built-in evaluation queries.")
@click.option("--reuse-dataset", is_flag=True, default=False,
                help="Use previously generated dataset conifigured \
                    in EVAL_DATASET_PATH environment variable")
@click.option("--output", default="evaluation_results.json", show_default=True,
              help="Path to write JSON evaluation results.")
@_top_k_option
@_index_dir_option
@_model_option
@_verbose_option
def evaluate(queries_file, reuse_dataset, output, top_k, index_dir, model, verbose):
    """
    Run RAGAS-style evaluation (context relevance, answer relevance, faithfulness).

    \b
    Examples:
      python cli.py evaluate
      python cli.py evaluate --reuse-dataset
      python cli.py evaluate --queries-file my_queries.txt --top-k 5
      python cli.py evaluate --output results_llama3.json --model llama3
    """
    if verbose:
        logging.getLogger().setLevel(logging.INFO)

    if model:
        os.environ["OLLAMA_MODEL"] = model

    index_file = os.path.join(index_dir, "cve.faiss")
    meta_file  = os.path.join(index_dir, "cve_meta.json")

    if not Path(index_file).exists():
        _echo_error(f"Index not found at '{index_file}'. Run `cve-rag ingest` first.")
        sys.exit(1)

    try:
        from evaluate_deepval import run_evaluation, EVAL_QUERIES
    except ImportError as e:
        _echo_error(str(e))
        sys.exit(1)

    if queries_file:
        queries = [
            line.strip()
            for line in Path(queries_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        click.secho(f"  Loaded {len(queries)} queries from {queries_file}.", fg="cyan")
    else:
        queries = EVAL_QUERIES
        click.secho(f"  Using {len(queries)} built-in evaluation queries.", fg="cyan")

    _echo_header("CVE-RAG › Evaluate")
    click.echo(f"  Queries : {len(queries)}")
    click.echo(f"  Top-K   : {top_k}")
    click.echo(f"  Output  : {output}")
    click.echo()

    run_evaluation(queries=queries, reuse_dataset=reuse_dataset, top_k=top_k, output_file=output)
    _echo_success(f"Results written to {output}")


# ── info ──────────────────────────────────────────────────────────────────────

@cli.command()
@_index_dir_option
def info(index_dir):
    """Show current index statistics, model settings, and Ollama server status."""
    import requests

    _echo_header("CVE-RAG › System Info")

    # Index
    index_file = os.path.join(index_dir, "cve.faiss")
    meta_file  = os.path.join(index_dir, "cve_meta.json")

    click.secho("  Index", bold=True)
    if Path(index_file).exists():
        try:
            import faiss
            idx = faiss.read_index(index_file)
            size_mb = Path(index_file).stat().st_size / 1_048_576
            click.secho(f"    ✔  {index_file}", fg="green")
            click.echo(f"       Vectors : {idx.ntotal:,}")
            click.echo(f"       Size    : {size_mb:.1f} MB")
        except Exception as e:
            _echo_warn(f"Could not read index: {e}")
    else:
        _echo_warn(f"No index found at '{index_file}'. Run `cve-rag ingest`.")

    if Path(meta_file).exists():
        with open(meta_file, encoding="utf-8") as f:
            meta = json.load(f)
        click.echo(f"       Metadata: {len(meta):,} records")
    click.echo()

    # Embedding model
    embed_model = os.getenv("EMBEDDING_MODEL",
                            "sentence-transformers/all-MiniLM-L6-v2")
    click.secho("  Embedding Model", bold=True)
    click.echo(f"    {embed_model}")
    click.echo()

    # Ollama
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model_name = os.getenv("OLLAMA_MODEL", "mistral")
    click.secho("  Ollama", bold=True)
    click.echo(f"    Server : {base_url}")
    click.echo(f"    Model  : {model_name}")
    try:
        r = requests.get(f"{base_url}/api/tags", timeout=4)
        models = [m["name"] for m in r.json().get("models", [])]
        click.secho(f"    Status : ✔  Connected", fg="green")
        click.echo(f"    Pulled models:")
        for m in models:
            marker = "→" if m.startswith(model_name) else " "
            click.echo(f"      {marker} {m}")
    except Exception:
        _echo_warn(f"Cannot reach Ollama at {base_url}. Run `ollama serve`.")
    click.echo()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cli()