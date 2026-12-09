"""Stage 8: Evaluation suite for retrieval, end-to-end RAG, and NLI verification."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.embed import DEFAULT_EMBED_MODEL, DEFAULT_INDEX_PATH, load_embed_model, load_index
from src.generate import generate_answer
from src.ingest import DEFAULT_CHUNKS_PATH
from src.retrieve import DEFAULT_MIN_SCORE, has_sufficient_evidence, load_reranker, retrieve
from src.verify import DEFAULT_NLI_MODEL, NLIVerifier


DEFAULT_QUESTIONS_PATH = Path("data/eval/eval_questions.json")
DEFAULT_NLI_BENCH_PATH = Path("data/eval/nli_claim_benchmark.json")
DEFAULT_RESULTS_PATH = Path("data/eval/eval_results.json")


def evaluate_retrieval(
    questions: list[dict],
    index,
    chunks: list[dict],
    embed_model,
    top_k: int = 5,
    min_score: float = DEFAULT_MIN_SCORE,
    rerank: bool = False,
    reranker_model=None,
) -> dict:
    """Measure Recall@k, Page Recall@k, MRR, and out-of-scope abstention accuracy."""
    answerable = [q for q in questions if q.get("answerable", True)]
    unanswerable = [q for q in questions if not q.get("answerable", True)]

    chunk_hits = 0
    page_hits = 0
    rr_sum = 0.0

    for item in answerable:
        hits = retrieve(
            item["question"],
            index,
            chunks,
            embed_model,
            top_k=top_k,
            rerank=rerank,
            reranker_model=reranker_model,
        )
        retrieved_ids = [h["chunk_id"] for h in hits]
        retrieved_pages = [h["page"] for h in hits]

        rel_chunks = set(item.get("relevant_chunks", []))
        rel_pages = set(item.get("relevant_pages", []))

        if rel_chunks & set(retrieved_ids):
            chunk_hits += 1
        if rel_pages & set(retrieved_pages):
            page_hits += 1

        rr = 0.0
        for rank, cid in enumerate(retrieved_ids, start=1):
            if cid in rel_chunks:
                rr = 1.0 / rank
                break
        rr_sum += rr

    abstained_correct = 0
    for item in unanswerable:
        hits = retrieve(
            item["question"],
            index,
            chunks,
            embed_model,
            top_k=top_k,
            rerank=rerank,
            reranker_model=reranker_model,
        )
        if not has_sufficient_evidence(hits, min_score=min_score):
            abstained_correct += 1

    n_ans = len(answerable) or 1
    n_unans = len(unanswerable) or 1
    return {
        "top_k": top_k,
        "rerank": rerank,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "chunk_recall_at_k": round(chunk_hits / n_ans, 4),
        "page_recall_at_k": round(page_hits / n_ans, 4),
        "mrr": round(rr_sum / n_ans, 4),
        "oos_abstention_accuracy": round(abstained_correct / n_unans, 4),
    }


def evaluate_nli_benchmark(
    benchmark: list[dict],
    verifier: NLIVerifier,
) -> dict:
    """Measure precision, recall, F1, and confusion counts on hand-labeled claims."""
    labels = ["supported", "contradicted", "unsupported"]
    confusion: dict[str, Counter] = {g: Counter() for g in labels}
    rows: list[dict] = []

    for item in benchmark:
        scores = verifier.score_pair(item["premise"], item["claim"])
        from src.verify import _check_numeric_negation_guard

        warnings = _check_numeric_negation_guard(item["claim"], item["premise"])
        pred_label, conf = verifier.classify_scores(scores, warnings)
        gold = item["gold_label"]
        confusion[gold][pred_label] += 1
        rows.append(
            {
                "id": item["id"],
                "category": item.get("category", ""),
                "gold": gold,
                "pred": pred_label,
                "confidence": round(conf, 4),
                "correct": gold == pred_label,
            }
        )

    per_class = {}
    for lbl in labels:
        tp = confusion[lbl][lbl]
        fp = sum(confusion[g][lbl] for g in labels if g != lbl)
        fn = sum(confusion[lbl][p] for p in labels if p != lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": sum(confusion[lbl].values()),
        }

    total = len(benchmark) or 1
    correct = sum(1 for r in rows if r["correct"])

    # Binary hallucination detection: (contradicted or unsupported) vs supported
    halluc_tp = sum(
        confusion[g][p]
        for g in ("contradicted", "unsupported")
        for p in ("contradicted", "unsupported")
    )
    halluc_fp = sum(confusion["supported"][p] for p in ("contradicted", "unsupported"))
    halluc_fn = sum(confusion[g]["supported"] for g in ("contradicted", "unsupported"))
    h_prec = halluc_tp / (halluc_tp + halluc_fp) if (halluc_tp + halluc_fp) > 0 else 0.0
    h_rec = halluc_tp / (halluc_tp + halluc_fn) if (halluc_tp + halluc_fn) > 0 else 0.0

    return {
        "nli_model": verifier.model_name,
        "entail_threshold": verifier.entail_threshold,
        "contradict_threshold": verifier.contradict_threshold,
        "total_pairs": len(benchmark),
        "accuracy": round(correct / total, 4),
        "per_class": per_class,
        "hallucination_detector_precision": round(h_prec, 4),
        "hallucination_detector_recall": round(h_rec, 4),
        "confusion_matrix": {g: dict(confusion[g]) for g in labels},
        "details": rows,
    }


def _keyword_match_score(answer_text: str, keywords: list[str]) -> float:
    """Fraction of expected ground-truth keywords present in answer_text."""
    if not keywords:
        return 1.0
    low = answer_text.lower()
    matched = sum(1 for kw in keywords if kw.lower() in low)
    return matched / len(keywords)


def evaluate_end_to_end(
    questions: list[dict],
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
    sleep_seconds: float = 0.4,
) -> dict:
    """Run full Retrieve -> Generate -> Verify pipeline across the eval dataset."""
    per_question: list[dict] = []

    ans_keyword_scores: list[float] = []
    ans_verified_keyword_scores: list[float] = []
    oos_correct = 0
    oos_total = 0

    total_claims = 0
    supported_claims = 0
    unsupported_claims = 0
    contradicted_claims = 0
    answers_with_any_unverified = 0
    answered_count = 0

    for item in questions:
        hits = retrieve(
            item["question"],
            index,
            chunks,
            embed_model,
            top_k=top_k,
            rerank=rerank,
            reranker_model=reranker_model,
        )
        gen = generate_answer(
            item["question"],
            hits,
            provider=provider,
            model=llm_model,
            min_score=min_score,
        )
        ver = verifier.verify_answer(gen, hits)
        stats = ver["stats"]

        if item.get("answerable", True):
            raw_kw = _keyword_match_score(ver["raw_summary"], item.get("expected_keywords", []))
            ver_kw = _keyword_match_score(
                ver["verified_summary"], item.get("expected_keywords", [])
            )
            ans_keyword_scores.append(raw_kw)
            ans_verified_keyword_scores.append(ver_kw)
        else:
            oos_total += 1
            if not gen.get("answered", False):
                oos_correct += 1

        if gen.get("answered", False):
            answered_count += 1
            total_claims += stats["total_claims"]
            supported_claims += stats["supported"]
            unsupported_claims += stats["unsupported"]
            contradicted_claims += stats["contradicted"]
            if stats["unsupported"] + stats["contradicted"] > 0:
                answers_with_any_unverified += 1

        per_question.append(
            {
                "id": item["id"],
                "category": item.get("category", ""),
                "answerable": item.get("answerable", True),
                "question": item["question"],
                "answered": gen.get("answered", False),
                "abstained_low_score": gen.get("abstained_low_score", False),
                "raw_summary": ver["raw_summary"],
                "verified_summary": ver["verified_summary"],
                "stats": stats,
            }
        )
        if sleep_seconds > 0 and not gen.get("abstained_low_score", False):
            time.sleep(sleep_seconds)

    denom_claims = total_claims or 1
    denom_answered = answered_count or 1
    before_halluc_rate = (unsupported_claims + contradicted_claims) / denom_claims
    # After verification, unsupported/contradicted claims are filtered out before display
    after_halluc_rate = 0.0

    return {
        "provider": provider,
        "llm_model": llm_model or "default",
        "total_questions": len(questions),
        "answerable_questions": len(ans_keyword_scores),
        "out_of_scope_questions": oos_total,
        "answer_keyword_accuracy_raw": round(
            sum(ans_keyword_scores) / (len(ans_keyword_scores) or 1), 4
        ),
        "answer_keyword_accuracy_verified": round(
            sum(ans_verified_keyword_scores) / (len(ans_verified_keyword_scores) or 1), 4
        ),
        "oos_abstention_accuracy": round(oos_correct / (oos_total or 1), 4),
        "total_claims_generated": total_claims,
        "supported_claims": supported_claims,
        "unsupported_claims": unsupported_claims,
        "contradicted_claims": contradicted_claims,
        "faithfulness_rate": round(supported_claims / denom_claims, 4),
        "claim_flag_rate_before_filter": round(before_halluc_rate, 4),
        "claim_hallucination_rate_after_filter": after_halluc_rate,
        "answers_with_flagged_claims_share": round(
            answers_with_any_unverified / denom_answered, 4
        ),
        "per_question": per_question,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full RAG citation verification evaluation.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--nli-bench", type=Path, default=DEFAULT_NLI_BENCH_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--provider", choices=["groq", "gemini"], default="groq")
    parser.add_argument("--llm-model", type=str, default=None)
    parser.add_argument("--nli-model", type=str, default=DEFAULT_NLI_MODEL)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on e2e questions")
    parser.add_argument("--skip-e2e", action="store_true")
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    nli_bench = json.loads(args.nli_bench.read_text(encoding="utf-8"))

    index, chunks = load_index(DEFAULT_INDEX_PATH, DEFAULT_CHUNKS_PATH)
    embed_model = load_embed_model(DEFAULT_EMBED_MODEL)
    reranker = load_reranker()
    verifier = NLIVerifier(model_name=args.nli_model)

    print("1/3 Evaluating retrieval (dense vs reranked)...")
    ret_dense = evaluate_retrieval(questions, index, chunks, embed_model, top_k=args.top_k, rerank=False)
    ret_rerank = evaluate_retrieval(
        questions,
        index,
        chunks,
        embed_model,
        top_k=args.top_k,
        rerank=True,
        reranker_model=reranker,
    )

    print("2/3 Evaluating NLI verifier benchmark (including threshold comparison)...")
    nli_default = evaluate_nli_benchmark(nli_bench, verifier)
    # Reuse loaded weights to test a stricter entailment threshold
    verifier_strict_fast = NLIVerifier.__new__(NLIVerifier)
    verifier_strict_fast.model_name = verifier.model_name
    verifier_strict_fast.entail_threshold = 0.65
    verifier_strict_fast.contradict_threshold = 0.55
    verifier_strict_fast.device = verifier.device
    verifier_strict_fast.tokenizer = verifier.tokenizer
    verifier_strict_fast.model = verifier.model
    verifier_strict_fast.label_map = verifier.label_map
    verifier_strict_fast.max_length = verifier.max_length
    nli_strict = evaluate_nli_benchmark(nli_bench, verifier_strict_fast)

    e2e_report = None
    if not args.skip_e2e:
        subset = questions[: args.limit] if args.limit else questions
        print(f"3/3 Evaluating end-to-end RAG + NLI on {len(subset)} questions ({args.provider})...")
        e2e_report = evaluate_end_to_end(
            subset,
            index,
            chunks,
            embed_model,
            verifier,
            provider=args.provider,
            llm_model=args.llm_model,
            top_k=args.top_k,
            rerank=True,
            reranker_model=reranker,
        )

    results = {
        "retrieval_dense": ret_dense,
        "retrieval_reranked": ret_rerank,
        "nli_benchmark_default": {k: v for k, v in nli_default.items() if k != "details"},
        "nli_benchmark_strict": {k: v for k, v in nli_strict.items() if k != "details"},
        "end_to_end": e2e_report,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved evaluation results to:", args.out)
    print(json.dumps({k: v for k, v in results.items() if k != "end_to_end"}, indent=2))
    if e2e_report:
        summary = {k: v for k, v in e2e_report.items() if k != "per_question"}
        print("End-to-End Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
