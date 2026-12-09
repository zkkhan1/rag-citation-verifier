"""Stage 4: Embed document chunks with SentenceTransformers and build a FAISS index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.ingest import DEFAULT_CHUNKS_PATH, DEFAULT_PDF_PATH, chunk_pages, load_chunks, load_pdf, save_chunks


DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
DEFAULT_INDEX_PATH = Path("data/processed/index.faiss")


def load_embed_model(model_name: str = DEFAULT_EMBED_MODEL) -> SentenceTransformer:
    """Load a SentenceTransformer embedding model."""
    return SentenceTransformer(model_name)


def embed_texts(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = 32,
    show_progress: bool = False,
) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings (cosine = inner product)."""
    if not texts:
        dim = model.get_sentence_embedding_dimension()
        return np.zeros((0, dim), dtype="float32")

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype="float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Create a FAISS IndexFlatIP over L2-normalized embeddings."""
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {embeddings.shape}")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    if len(embeddings) > 0:
        index.add(embeddings)
    return index


def build_index_from_chunks(
    chunks: list[dict],
    model: SentenceTransformer | None = None,
    model_name: str = DEFAULT_EMBED_MODEL,
    show_progress: bool = False,
) -> tuple[faiss.IndexFlatIP, SentenceTransformer]:
    """Embed chunks and return an in-memory FAISS index plus the embedder."""
    embed_model = model or load_embed_model(model_name)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts, embed_model, show_progress=show_progress)
    index = build_faiss_index(embeddings)
    return index, embed_model


def save_index(index: faiss.Index, path: str | Path = DEFAULT_INDEX_PATH) -> Path:
    """Save a FAISS index to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out))
    return out


def load_index(
    index_path: str | Path = DEFAULT_INDEX_PATH,
    chunks_path: str | Path = DEFAULT_CHUNKS_PATH,
) -> tuple[faiss.Index, list[dict]]:
    """Load a persisted FAISS index and its matching chunk metadata."""
    idx_file = Path(index_path)
    if not idx_file.exists():
        raise FileNotFoundError(f"FAISS index not found: {idx_file}")
    index = faiss.read_index(str(idx_file))
    chunks = load_chunks(chunks_path)
    if index.ntotal != len(chunks):
        raise ValueError(
            f"Index count ({index.ntotal}) does not match chunks count ({len(chunks)})."
        )
    return index, chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and save a FAISS index for chunks.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH)
    parser.add_argument("--index-out", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--model", type=str, default=DEFAULT_EMBED_MODEL)
    args = parser.parse_args()

    if args.chunks.exists():
        chunks = load_chunks(args.chunks)
    else:
        pages = load_pdf(args.pdf)
        chunks = chunk_pages(pages)
        save_chunks(chunks, args.chunks)

    index, _ = build_index_from_chunks(chunks, model_name=args.model, show_progress=True)
    saved = save_index(index, args.index_out)
    print(f"Indexed {index.ntotal} chunks (dim={index.d}) with {args.model}")
    print(f"Saved FAISS index to: {saved}")
