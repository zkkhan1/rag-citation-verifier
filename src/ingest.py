"""Stage 3: PDF ingestion and overlapping character chunking using PyMuPDF."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pymupdf


DEFAULT_PDF_PATH = Path("data/raw/pmkisan.pdf")
DEFAULT_CHUNKS_PATH = Path("data/processed/chunks.json")


def _clean_text(text: str) -> str:
    """Normalize PDF whitespace while preserving paragraph breaks."""
    text = text.replace("\x00", " ")
    # Collapse runs of spaces/tabs on a line without merging separate lines
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines into a double newline
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pages(doc: pymupdf.Document) -> list[tuple[int, str]]:
    """Extract (1-indexed page_number, cleaned_text) pairs from an open PDF."""
    pages: list[tuple[int, str]] = []
    for page_idx in range(len(doc)):
        raw_text = doc[page_idx].get_text("text")
        cleaned = _clean_text(raw_text)
        if cleaned:
            pages.append((page_idx + 1, cleaned))
    return pages


def load_pdf(path: str | Path) -> list[tuple[int, str]]:
    """Load a PDF from disk and return [(page_number, text), ...]."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    with pymupdf.open(pdf_path) as doc:
        pages = _extract_pages(doc)

    if not pages:
        raise ValueError(
            f"No extractable text found in {pdf_path}. "
            "The PDF may be scanned images and require OCR."
        )
    return pages


def load_pdf_bytes(data: bytes) -> list[tuple[int, str]]:
    """Load a PDF from in-memory bytes (used by the Streamlit UI)."""
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        pages = _extract_pages(doc)

    if not pages:
        raise ValueError(
            "No extractable text found in uploaded PDF. "
            "The PDF may be scanned images and require OCR."
        )
    return pages


def _find_split_end(text: str, start: int, target_end: int) -> int:
    """Prefer breaking on a sentence or word boundary near target_end."""
    if target_end >= len(text):
        return len(text)

    window_start = max(start + int((target_end - start) * 0.6), start + 1)
    snippet = text[window_start:target_end]

    for sep in ("\n\n", ". ", ".\n", "? ", "! ", "; ", "\n", " "):
        pos = snippet.rfind(sep)
        if pos != -1:
            return window_start + pos + len(sep)
    return target_end


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 800,
    overlap: int = 150,
) -> list[dict]:
    """Split (page_number, text) pairs into overlapping chunks with page metadata.

    Keeping chunk_size around 800 characters (~150-200 tokens) ensures every
    premise fits comfortably inside the NLI verifier's 512-token limit.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks: list[dict] = []
    chunk_id = 1

    for page_num, text in pages:
        start = 0
        text_len = len(text)

        while start < text_len:
            target_end = min(start + chunk_size, text_len)
            end = _find_split_end(text, start, target_end)
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "id": chunk_id,
                        "page": page_num,
                        "text": chunk_text,
                    }
                )
                chunk_id += 1

            if end >= text_len:
                break

            next_start = max(end - overlap, start + 1)
            start = next_start

    return chunks


def check_text_quality(chunks: list[dict]) -> dict:
    """Basic sanity check to flag garbled encoding or scanned/empty PDFs."""
    total_chars = sum(len(c["text"]) for c in chunks)
    if total_chars == 0:
        return {"ok": False, "reason": "Zero characters extracted."}

    printable_chars = sum(
        sum(1 for ch in c["text"] if ch.isprintable() or ch in "\n\r\t")
        for c in chunks
    )
    printable_ratio = printable_chars / total_chars
    avg_len = total_chars / len(chunks)
    return {
        "ok": printable_ratio >= 0.95 and avg_len >= 40,
        "total_chars": total_chars,
        "avg_chunk_chars": round(avg_len, 1),
        "printable_ratio": round(printable_ratio, 4),
    }


def save_chunks(chunks: list[dict], out_path: str | Path = DEFAULT_CHUNKS_PATH) -> Path:
    """Persist chunks as JSON for downstream embedding and retrieval."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_chunks(path: str | Path = DEFAULT_CHUNKS_PATH) -> list[dict]:
    """Load previously saved chunks from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest and chunk a PDF document.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF_PATH, help="Path to PDF")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--out", type=Path, default=DEFAULT_CHUNKS_PATH)
    args = parser.parse_args()

    pages = load_pdf(args.pdf)
    chunks = chunk_pages(pages, chunk_size=args.chunk_size, overlap=args.overlap)
    quality = check_text_quality(chunks)
    saved_path = save_chunks(chunks, args.out)

    print(f"{len(pages)} pages -> {len(chunks)} chunks")
    print(f"Quality check: {quality}")
    print(f"Saved chunks to: {saved_path}\n")

    for chunk in chunks[:3]:
        print(f"--- Chunk {chunk['id']} (page {chunk['page']}) ---")
        print(chunk["text"])
        print()
