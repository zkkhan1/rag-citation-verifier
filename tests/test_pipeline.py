"""Fast offline unit tests for ingestion, generation parsing, and verification logic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generate import NOT_FOUND_MESSAGE, _extract_json, _normalize_generation
from src.ingest import check_text_quality, chunk_pages
from src.retrieve import has_sufficient_evidence
from src.verify import _check_numeric_negation_guard, split_claims


class TestIngestion(unittest.TestCase):
    def test_chunk_pages_preserves_page_numbers_and_overlap(self) -> None:
        long_text = " ".join(f"Sentence {i} explains PM-KISAN rules." for i in range(60))
        pages = [(1, "Cover page"), (2, long_text)]
        chunks = chunk_pages(pages, chunk_size=300, overlap=80)

        self.assertGreater(len(chunks), 3)
        self.assertEqual(chunks[0]["page"], 1)
        self.assertTrue(all(c["page"] == 2 for c in chunks[1:]))
        self.assertEqual([c["id"] for c in chunks], list(range(1, len(chunks) + 1)))

    def test_quality_check(self) -> None:
        chunks = [{"id": 1, "page": 1, "text": "A" * 100}]
        q = check_text_quality(chunks)
        self.assertTrue(q["ok"])
        self.assertEqual(q["printable_ratio"], 1.0)


class TestRetrievalAndGenerationHelpers(unittest.TestCase):
    def test_has_sufficient_evidence_abstains_on_low_scores(self) -> None:
        low_hits = [{"chunk_id": 1, "page": 2, "text": "foo", "score": 0.14}]
        high_hits = [{"chunk_id": 1, "page": 2, "text": "foo", "score": 0.58}]
        self.assertFalse(has_sufficient_evidence(low_hits, min_score=0.25))
        self.assertTrue(has_sufficient_evidence(high_hits, min_score=0.25))
        self.assertFalse(has_sufficient_evidence([], min_score=0.25))

    def test_extract_json_handles_fences(self) -> None:
        raw = '```json\n{"answered": true, "summary": "Rs.6000 [3].", "claims": [{"claim": "Rs.6000", "citations": [3]}]}\n```'
        parsed = _extract_json(raw)
        self.assertTrue(parsed["answered"])
        self.assertEqual(parsed["claims"][0]["citations"], [3])

    def test_normalize_generation_filters_invalid_citations(self) -> None:
        parsed = {
            "answered": True,
            "summary": "Benefit is Rs.6000 [3].",
            "claims": [
                {"claim": "Benefit is Rs.6000.", "citations": [3, 999, "bad"]},
            ],
        }
        norm = _normalize_generation(parsed, valid_ids={3, 5})
        self.assertTrue(norm["answered"])
        self.assertEqual(norm["claims"][0]["citations"], [3])

    def test_normalize_generation_unanswered_returns_standard_message(self) -> None:
        norm = _normalize_generation({"answered": False, "claims": []}, valid_ids={1})
        self.assertFalse(norm["answered"])
        self.assertEqual(norm["summary"], NOT_FOUND_MESSAGE)


class TestVerificationHelpers(unittest.TestCase):
    def test_split_claims_preserves_abbreviations_and_extracts_citations(self) -> None:
        text = "Under PM-KISAN Rs.6000 is paid yearly [3]. Payments happen in 3 installments [42]."
        claims = split_claims(text)
        self.assertEqual(len(claims), 2)
        self.assertEqual(claims[0]["citations"], [3])
        self.assertEqual(claims[1]["citations"], [42])

    def test_numeric_and_negation_guard(self) -> None:
        premise = "Eligible farmers receive Rs.6000 per year and NRIs are excluded."
        wrong_num = "Eligible farmers receive Rs.12000 per year."
        warnings = _check_numeric_negation_guard(wrong_num, premise)
        self.assertTrue(any("12000" in w and "Numeric mismatch" in w for w in warnings))


if __name__ == "__main__":
    unittest.main()
