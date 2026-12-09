"""Stages 5 & 6: Grounded LLM answer generation with structured JSON citations."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests
from dotenv import load_dotenv

from src.embed import DEFAULT_EMBED_MODEL, DEFAULT_INDEX_PATH, load_embed_model, load_index
from src.ingest import DEFAULT_CHUNKS_PATH
from src.retrieve import DEFAULT_MIN_SCORE, has_sufficient_evidence, retrieve


load_dotenv()

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
NOT_FOUND_MESSAGE = (
    "I could not find enough information in the provided document to answer this question."
)

SYSTEM_PROMPT = """You are a strict document-grounded question-answering assistant.
Answer the user's question ONLY using the numbered source chunks provided in the context.

Rules:
1. Do NOT use any external knowledge, assumptions, or unstated facts.
2. Every factual statement must be split into concise, atomic claims in the "claims" array, and each claim MUST cite one or more exact chunk IDs from the context (e.g., [3] or [3, 5]).
3. Never invent a chunk ID that is not present in the context.
4. Keep each claim short, self-contained, and faithful to the exact numbers, dates, and negations in the source text.
5. If the context does not contain enough information to answer the question, set "answered" to false, set "summary" to "I could not find enough information in the provided document to answer this question.", and return "claims": [].

Return ONLY valid JSON with this exact schema:
{
  "answered": true or false,
  "summary": "Concise answer citing chunk IDs like [3].",
  "claims": [
    {
      "claim": "Single atomic factual claim.",
      "citations": [3]
    }
  ]
}"""


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks as numbered context blocks with page metadata."""
    blocks = []
    for item in chunks:
        cid = item["chunk_id"]
        page = item["page"]
        blocks.append(f"[{cid}] (Page {page})\n{item['text']}")
    return "\n\n---\n\n".join(blocks)


def _extract_json(raw_text: str) -> dict:
    """Parse JSON from an LLM response, stripping markdown fences if present."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0)
    return json.loads(text)


def _post_with_retry(
    url: str,
    headers: dict,
    payload: dict,
    timeout: int = 45,
    max_retries: int = 4,
) -> requests.Response:
    """POST with exponential backoff on rate limits (429) or transient 5xx errors."""
    last_resp: requests.Response | None = None
    for attempt in range(max_retries):
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        last_resp = resp
        if resp.status_code not in (429, 500, 502, 503, 504):
            return resp
        retry_after = resp.headers.get("Retry-After")
        wait_s = float(retry_after) if retry_after and retry_after.isdigit() else (2**attempt) * 1.5
        time.sleep(min(wait_s, 20.0))
    assert last_resp is not None
    return last_resp


def _call_groq(
    messages: list[dict],
    model: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.0,
    timeout: int = 45,
) -> str:
    """Call Groq's OpenAI-compatible chat completions endpoint with JSON mode."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in .env")

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    resp = _post_with_retry(url, headers, payload, timeout=timeout)
    if not resp.ok:
        raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _call_gemini(
    system_prompt: str,
    user_prompt: str,
    model: str = DEFAULT_GEMINI_MODEL,
    temperature: float = 0.0,
    timeout: int = 45,
) -> str:
    """Call Google Gemini REST generateContent endpoint with JSON mime type."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }
    resp = _post_with_retry(url, headers, payload, timeout=timeout)
    if not resp.ok:
        raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {data}")
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(part.get("text", "") for part in parts)


def _normalize_generation(parsed: dict, valid_ids: set[int]) -> dict:
    """Validate and clean the LLM's structured JSON output."""
    answered = bool(parsed.get("answered", False))
    summary = str(parsed.get("summary", "")).strip() or NOT_FOUND_MESSAGE
    raw_claims = parsed.get("claims", [])

    cleaned_claims: list[dict] = []
    if isinstance(raw_claims, list):
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            claim_text = str(item.get("claim", "")).strip()
            if not claim_text:
                continue
            raw_cites = item.get("citations", [])
            citations: list[int] = []
            if isinstance(raw_cites, list):
                for c in raw_cites:
                    try:
                        cid = int(c)
                    except (TypeError, ValueError):
                        continue
                    if cid in valid_ids and cid not in citations:
                        citations.append(cid)
            cleaned_claims.append({"claim": claim_text, "citations": citations})

    if not answered or not cleaned_claims:
        return {
            "answered": False,
            "summary": NOT_FOUND_MESSAGE if not answered else summary,
            "claims": cleaned_claims,
        }

    return {
        "answered": True,
        "summary": summary,
        "claims": cleaned_claims,
    }


def generate_answer(
    query: str,
    retrieved_chunks: list[dict],
    provider: str = "groq",
    model: str | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
) -> dict:
    """Generate a grounded structured answer from retrieved chunks."""
    if not has_sufficient_evidence(retrieved_chunks, min_score=min_score):
        return {
            "answered": False,
            "summary": NOT_FOUND_MESSAGE,
            "claims": [],
            "provider": provider,
            "model": model or "",
            "abstained_low_score": True,
        }

    context = format_context(retrieved_chunks)
    user_prompt = (
        f"Context chunks:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Remember: answer ONLY from the context chunks above and return valid JSON."
    )

    provider_norm = provider.lower().strip()
    if provider_norm == "groq":
        chosen_model = model or DEFAULT_GROQ_MODEL
        raw = _call_groq(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model=chosen_model,
        )
    elif provider_norm == "gemini":
        chosen_model = model or DEFAULT_GEMINI_MODEL
        raw = _call_gemini(SYSTEM_PROMPT, user_prompt, model=chosen_model)
    else:
        raise ValueError(f"Unsupported provider: {provider}. Use 'groq' or 'gemini'.")

    parsed = _extract_json(raw)
    valid_ids = {item["chunk_id"] for item in retrieved_chunks}
    result = _normalize_generation(parsed, valid_ids)
    result["provider"] = provider_norm
    result["model"] = chosen_model
    result["abstained_low_score"] = False
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a citation-grounded answer.")
    parser.add_argument(
        "query",
        nargs="?",
        default="How much money does an eligible farmer family receive per year under PM-KISAN, and how is it transferred?",
    )
    parser.add_argument("--provider", choices=["groq", "gemini"], default="groq")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS_PATH)
    parser.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL)
    args = parser.parse_args()

    index, chunks = load_index(args.index, args.chunks)
    embed_model = load_embed_model(args.embed_model)
    hits = retrieve(args.query, index, chunks, embed_model, top_k=args.top_k)

    output = generate_answer(args.query, hits, provider=args.provider, model=args.model)
    print(json.dumps(output, indent=2, ensure_ascii=False))
