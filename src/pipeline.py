"""End-to-end RAG with Citation Verification pipeline orchestrator."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embed import DEFAULT_EMBED_MODEL, build_index_from_chunks, load_embed_model
from src.generate import generate_answer
from src.ingest import chunk_pages, load_pdf, load_pdf_bytes
from src.retrieve import DEFAULT_MIN_SCORE, load_reranker, retrieve
from src.verify import (
    DEFAULT_CONTRADICT_THRESHOLD,
    DEFAULT_ENTAIL_THRESHOLD,
    DEFAULT_NLI_MODEL,
    NLIVerifier,
)


def build_rag_knowledge_base(
    pdf_path: str | Path | None = None,
    pdf_bytes: bytes | None = None,
    chunk_size: int = 800,
    overlap: int = 150,
    embed_model_name: str = DEFAULT_EMBED_MODEL,
    embed_model=None,
) -> dict:
    """Ingest a PDF (from path or bytes), chunk it, and build an in-memory FAISS index."""
    if pdf_bytes is not None:
        pages = load_pdf_bytes(pdf_bytes)
    elif pdf_path is not None:
        pages = load_pdf(pdf_path)
    else:
        raise ValueError("Provide either pdf_path or pdf_bytes.")

    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    model = embed_model or load_embed_model(embed_model_name)
    index, model = build_index_from_chunks(chunks, model=model)
    return {
        "pages": pages,
        "chunks": chunks,
        "index": index,
        "embed_model": model,
    }


def run_verified_rag(
    query: str,
    index,
    chunks: list[dict],
    embed_model,
    verifier: NLIVerifier,
    provider: str = "groq",
    llm_model: str | None = None,
    top_k: int = 5,
    min_score: float = DEFAULT_MIN_SCORE,
    rerank: bool = False,
    reranker_model=None,
) -> dict:
    """Execute Retrieve -> Generate (with citations) -> Verify (NLI)."""
    retrieved = retrieve(
        query=query,
        index=index,
        chunks=chunks,
        embed_model=embed_model,
        top_k=top_k,
        rerank=rerank,
        reranker_model=reranker_model,
    )
    generation = generate_answer(
        query=query,
        retrieved_chunks=retrieved,
        provider=provider,
        model=llm_model,
        min_score=min_score,
    )
    verification = verifier.verify_answer(generation, retrieved)

    return {
        "query": query,
        "retrieved": retrieved,
        "generation": generation,
        "verification": verification,
    }


def create_default_verifier(
    nli_model: str = DEFAULT_NLI_MODEL,
    entail_threshold: float = DEFAULT_ENTAIL_THRESHOLD,
    contradict_threshold: float = DEFAULT_CONTRADICT_THRESHOLD,
) -> NLIVerifier:
    """Construct an NLIVerifier with configurable thresholds."""
    return NLIVerifier(
        model_name=nli_model,
        entail_threshold=entail_threshold,
        contradict_threshold=contradict_threshold,
    )
