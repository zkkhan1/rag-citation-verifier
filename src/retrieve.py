"""Stage 4: Dense FAISS retrieval with optional cross-encoder reranking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import faiss
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.embed import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_INDEX_PATH,
    embed_texts,
    load_embed_model,
    load_index,
)
from src.ingest import DEFAULT_CHUNKS_PATH


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_MIN_SCORE = 0.25


def load_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoder:
    """Load an optional cross-encoder reranker."""
    return CrossEncoder(model_name)


def retrieve(
    query: str,
    index: faiss.Index,
    chunks: list[dict],
    embed_model: SentenceTransformer,
    top_k: int = 5,
    rerank: bool = False,
    reranker_model: CrossEncoder | None = None,
) -> list[dict]:
    """Retrieve the top-k chunks for a query with similarity scores and page metadata."""
    if not query.strip() or index.ntotal == 0:
        return []

    candidate_k = min(max(top_k * 3, 15), index.ntotal) if rerank else min(top_k, index.ntotal)
    query_vec = embed_texts([query], embed_model)
    scores, indices = index.search(query_vec, candidate_k)

    results: list[dict] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        chunk = chunks[idx]
        results.append(
            {
                "chunk_id": chunk["id"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": float(score),
            }
        )

    if rerank and results:
        reranker = reranker_model or load_reranker()
        pairs = [(query, item["text"]) for item in results]
        rerank_scores = reranker.predict(pairs)
        for item, r_score in zip(results, rerank_scores):
            item["rerank_score"] = float(r_score)
        results.sort(key=lambda item: item["rerank_score"], reverse=True)

    return results[:top_k]


def has_sufficient_evidence(
    results: list[dict],
    min_score: float = DEFAULT_MIN_SCORE,
) -> bool:
    """Return True if at least one retrieved chunk clears the similarity threshold."""
    if not results:
        return False
    best_score = max(item["score"] for item in results)
    return best_score >= min_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test dense retrieval over indexed chunks.")
    parser.add_argument(
        "query",
        nargs="?",
        default="How much financial benefit is given per year under PM-KISAN?",
    )
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--model", type=str, default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()

    index, chunks = load_index(args.index, args.chunks)
    embed_model = load_embed_model(args.model)
    hits = retrieve(args.query, index, chunks, embed_model, top_k=args.top_k, rerank=args.rerank)

    print(f"Query: {args.query}")
    print(f"Sufficient evidence: {has_sufficient_evidence(hits)}\n")
    for rank, hit in enumerate(hits, start=1):
        preview = hit["text"].replace("\n", " ")[:220]
        extra = f" | rerank={hit['rerank_score']:.3f}" if "rerank_score" in hit else ""
        print(f"#{rank} [chunk {hit['chunk_id']}, page {hit['page']}] score={hit['score']:.3f}{extra}")
        print(f"   {preview}...\n")
