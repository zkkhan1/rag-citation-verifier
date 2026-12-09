"""Stage 7: Claim splitting and NLI-based citation verification."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
ALT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

DEFAULT_ENTAIL_THRESHOLD = 0.50
DEFAULT_CONTRADICT_THRESHOLD = 0.55


def split_claims(text: str) -> list[dict]:
    """Split free-form text with inline citations like [3] into atomic claim dicts."""
    if not text or not text.strip():
        return []

    # Protect common abbreviations and decimal numbers from sentence splitting
    protected = re.sub(r"\b(Rs|Dr|Mr|Mrs|Ms|No|St|e\.g|i\.e|vs)\.", r"\1<DOT>", text)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", protected.strip())

    claims: list[dict] = []
    for sent in raw_sentences:
        restored = sent.replace("<DOT>", ".").strip()
        if not restored:
            continue
        cites = [int(n) for n in re.findall(r"\[(\d+)\]", restored)]
        clean_claim = re.sub(r"\s*\[(?:\d+(?:\s*,\s*\d+)*)\]", "", restored).strip()
        if clean_claim:
            claims.append({"claim": clean_claim, "citations": list(dict.fromkeys(cites))})
    return claims


def _extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens (e.g. '6000', '2', '10000') for sanity checks."""
    nums = re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", text)
    return {n.replace(",", "") for n in nums}


def _has_negation(text: str) -> bool:
    """Detect explicit negation cues to warn on NLI negation blind spots."""
    return bool(
        re.search(
            r"\b(not|no|never|neither|nor|cannot|can't|won't|don't|doesn't|didn't|excluded|ineligible|without)\b",
            text,
            re.IGNORECASE,
        )
    )


def _check_numeric_negation_guard(claim: str, premise: str) -> list[str]:
    """Flag potential numeric mismatches or negation polarity shifts."""
    warnings: list[str] = []
    claim_nums = _extract_numbers(claim)
    premise_nums = _extract_numbers(premise)
    unseen_nums = claim_nums - premise_nums
    if unseen_nums and premise_nums:
        warnings.append(
            f"Numeric mismatch: claim uses {sorted(unseen_nums)} while source has {sorted(premise_nums)}"
        )
    elif unseen_nums:
        warnings.append(f"Claim mentions digits not verbatim in source: {sorted(unseen_nums)}")

    if _has_negation(claim) != _has_negation(premise):
        warnings.append("Negation polarity differs between claim and cited passage")
    return warnings


def _premise_windows(text: str, max_windows: int = 8) -> list[str]:
    """Generate focused 1- and 2-sentence premise windows plus the full chunk.

    NLI models are trained mostly on 1-2 sentence premises, so scoring focused
    sub-windows inside a multi-paragraph chunk prevents valid claims from
    being diluted by unrelated surrounding clauses.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    protected = re.sub(r"\b(Rs|Dr|Mr|Mrs|Ms|No|St|e\.g|i\.e|vs)\.", r"\1<DOT>", cleaned)
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    raw_parts = [
        p.replace("<DOT>", ".").strip()
        for p in re.split(r"(?<=[.!?])\s+|\n{2,}", protected)
        if len(p.strip()) >= 20
    ]

    windows: list[str] = [cleaned]
    for i in range(len(raw_parts)):
        if raw_parts[i] not in windows:
            windows.append(raw_parts[i])
        if i + 1 < len(raw_parts):
            pair = f"{raw_parts[i]} {raw_parts[i + 1]}"
            if pair not in windows:
                windows.append(pair)
        if len(windows) >= max_windows:
            break
    return windows[:max_windows]


class NLIVerifier:
    """Natural Language Inference verifier using a Hugging Face sequence classifier."""

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        entail_threshold: float = DEFAULT_ENTAIL_THRESHOLD,
        contradict_threshold: float = DEFAULT_CONTRADICT_THRESHOLD,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.entail_threshold = entail_threshold
        self.contradict_threshold = contradict_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        self.label_map = self._resolve_label_map()
        max_len = getattr(self.tokenizer, "model_max_length", 512)
        self.max_length = 512 if max_len > 4096 else int(max_len)

    def _resolve_label_map(self) -> dict[str, int]:
        """Map canonical NLI labels ('entailment', 'neutral', 'contradiction') to logits."""
        id2label = getattr(self.model.config, "id2label", {})
        resolved: dict[str, int] = {}
        for idx, name in id2label.items():
            low = str(name).lower()
            if "entail" in low:
                resolved["entailment"] = int(idx)
            elif "contradict" in low:
                resolved["contradiction"] = int(idx)
            elif "neutral" in low:
                resolved["neutral"] = int(idx)

        if len(resolved) < 3:
            # Fallback for cross-encoder/nli-deberta-v3-* ordering
            resolved = {"contradiction": 0, "entailment": 1, "neutral": 2}
        return resolved

    def score_pair(self, premise: str, hypothesis: str) -> dict:
        """Compute NLI probabilities for (premise, hypothesis) with truncation check."""
        encoded = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        token_count = int(encoded["input_ids"].shape[1])
        # Detect if full un-truncated pair exceeded max_length
        raw_len = len(self.tokenizer.encode(premise, hypothesis, truncation=False))
        truncated = raw_len > self.max_length

        inputs = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().tolist()

        return {
            "entailment": float(probs[self.label_map["entailment"]]),
            "neutral": float(probs[self.label_map["neutral"]]),
            "contradiction": float(probs[self.label_map["contradiction"]]),
            "token_count": token_count,
            "truncated": truncated,
        }

    def classify_scores(self, scores: dict, warnings: list[str] | None = None) -> tuple[str, float]:
        """Convert NLI scores into supported / contradicted / unsupported."""
        entail = scores["entailment"]
        contradict = scores["contradiction"]

        # Guard against NLI overconfidence when a claim alters an explicit number
        has_numeric_mismatch = any(w.startswith("Numeric mismatch:") for w in (warnings or []))
        if has_numeric_mismatch and entail >= self.entail_threshold:
            if contradict >= 0.25:
                return "contradicted", contradict
            return "unsupported", max(scores["neutral"], 1.0 - entail)

        if contradict >= self.contradict_threshold and contradict > entail:
            return "contradicted", contradict
        if entail >= self.entail_threshold:
            return "supported", entail
        return "unsupported", max(scores["neutral"], entail, contradict)

    def verify_claim(
        self,
        claim: str,
        citations: list[int],
        chunk_lookup: dict[int, dict],
    ) -> dict:
        """Verify a single claim against its cited chunks."""
        valid_cites = [cid for cid in citations if cid in chunk_lookup]
        if not valid_cites:
            return {
                "claim": claim,
                "citations": citations,
                "label": "unsupported",
                "confidence": 0.0,
                "scores": {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0},
                "best_chunk_id": None,
                "best_page": None,
                "source_text": "",
                "warnings": ["No valid cited chunk found."],
                "truncated": False,
            }

        best_eval = None
        for cid in valid_cites:
            chunk = chunk_lookup[cid]
            windows = _premise_windows(chunk["text"])
            window_scores = [self.score_pair(w, claim) for w in windows]
            best_entail_scores = max(window_scores, key=lambda s: s["entailment"])
            best_contra_scores = max(window_scores, key=lambda s: s["contradiction"])
            # Use best entailment window unless another window clearly contradicts without entailment
            if (
                best_entail_scores["entailment"] < self.entail_threshold
                and best_contra_scores["contradiction"] > best_entail_scores["contradiction"]
            ):
                scores = {
                    **best_contra_scores,
                    "truncated": any(s["truncated"] for s in window_scores),
                }
            else:
                scores = {
                    **best_entail_scores,
                    "truncated": any(s["truncated"] for s in window_scores),
                }
            warnings = _check_numeric_negation_guard(claim, chunk["text"])
            label, conf = self.classify_scores(scores, warnings)
            candidate = {
                "cid": cid,
                "page": chunk["page"],
                "text": chunk["text"],
                "scores": scores,
                "label": label,
                "confidence": conf,
                "warnings": warnings,
            }
            if best_eval is None:
                best_eval = candidate
            else:
                # Prefer supported > contradicted > unsupported, breaking ties by entailment
                priority = {"supported": 2, "contradicted": 1, "unsupported": 0}
                if (priority[label], scores["entailment"]) > (
                    priority[best_eval["label"]],
                    best_eval["scores"]["entailment"],
                ):
                    best_eval = candidate

        # If a claim synthesizes across multiple cited chunks, also test their combined text
        if len(valid_cites) > 1 and best_eval["label"] != "supported":
            combined_text = "\n".join(chunk_lookup[cid]["text"] for cid in valid_cites)
            comb_scores = self.score_pair(combined_text, claim)
            comb_warnings = _check_numeric_negation_guard(claim, combined_text)
            comb_label, comb_conf = self.classify_scores(comb_scores, comb_warnings)
            if comb_label == "supported":
                best_eval = {
                    "cid": valid_cites[0],
                    "page": chunk_lookup[valid_cites[0]]["page"],
                    "text": combined_text,
                    "scores": comb_scores,
                    "label": comb_label,
                    "confidence": comb_conf,
                    "warnings": comb_warnings,
                }

        return {
            "claim": claim,
            "citations": valid_cites,
            "label": best_eval["label"],
            "confidence": round(best_eval["confidence"], 4),
            "scores": {
                k: round(best_eval["scores"][k], 4)
                for k in ("entailment", "neutral", "contradiction")
            },
            "best_chunk_id": best_eval["cid"],
            "best_page": best_eval["page"],
            "source_text": best_eval["text"],
            "warnings": best_eval["warnings"],
            "truncated": best_eval["scores"]["truncated"],
        }

    def verify_answer(
        self,
        generation: dict,
        chunks: list[dict],
    ) -> dict:
        """Verify all claims in a generated answer against retrieved or full chunks."""
        chunk_lookup = {
            item.get("chunk_id", item.get("id")): item
            for item in chunks
        }
        claims = generation.get("claims", [])
        if not claims and generation.get("answered") and generation.get("summary"):
            claims = split_claims(generation["summary"])

        verified_claims = [
            self.verify_claim(c["claim"], c.get("citations", []), chunk_lookup)
            for c in claims
        ]

        total = len(verified_claims)
        supported = sum(1 for c in verified_claims if c["label"] == "supported")
        contradicted = sum(1 for c in verified_claims if c["label"] == "contradicted")
        unsupported = sum(1 for c in verified_claims if c["label"] == "unsupported")
        faithfulness = round(supported / total, 4) if total > 0 else 1.0

        supported_sentences = [
            f"{c['claim']} [{', '.join(str(x) for x in c['citations'])}]"
            for c in verified_claims
            if c["label"] == "supported"
        ]
        if not generation.get("answered", False):
            verified_summary = generation.get("summary", "")
        elif supported_sentences:
            verified_summary = " ".join(supported_sentences)
        else:
            verified_summary = (
                "No claims in the draft answer passed NLI verification against the cited passages."
            )

        return {
            "answered": generation.get("answered", False),
            "raw_summary": generation.get("summary", ""),
            "verified_summary": verified_summary,
            "claims": verified_claims,
            "stats": {
                "total_claims": total,
                "supported": supported,
                "unsupported": unsupported,
                "contradicted": contradicted,
                "faithfulness": faithfulness,
                "hallucination_rate": round((unsupported + contradicted) / total, 4)
                if total > 0
                else 0.0,
            },
            "nli_model": self.model_name,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test NLI verification.")
    parser.add_argument("--model", type=str, default=DEFAULT_NLI_MODEL)
    args = parser.parse_args()

    sample_chunks = [
        {
            "chunk_id": 3,
            "page": 2,
            "text": (
                "Under the Scheme an amount of Rs.6000/- per year is released by the "
                "Central Government online directly into the bank accounts of the eligible "
                "farmers under Direct Benefit Transfer mode, subject to certain exclusions."
            ),
        }
    ]
    sample_gen = {
        "answered": True,
        "summary": "Eligible farmers receive Rs. 6000 per year [3].",
        "claims": [
            {
                "claim": "Eligible farmers receive Rs. 6000 per year via Direct Benefit Transfer.",
                "citations": [3],
            },
            {
                "claim": "Eligible farmers receive Rs. 12000 per year.",
                "citations": [3],
            },
            {
                "claim": "Farmers must repay the PM-KISAN amount within five years.",
                "citations": [3],
            },
        ],
    }

    verifier = NLIVerifier(model_name=args.model)
    report = verifier.verify_answer(sample_gen, sample_chunks)
    for item in report["claims"]:
        print(f"[{item['label'].upper()} | conf={item['confidence']:.2f}] {item['claim']}")
        if item["warnings"]:
            print(f"   warnings: {item['warnings']}")
    print("Stats:", report["stats"])
