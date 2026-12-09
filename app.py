"""Stage 8: Streamlit UI for RAG with Citation Verification."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.embed import DEFAULT_EMBED_MODEL, DEFAULT_INDEX_PATH, load_embed_model, load_index
from src.ingest import DEFAULT_CHUNKS_PATH, DEFAULT_PDF_PATH
from src.pipeline import build_rag_knowledge_base, run_verified_rag
from src.retrieve import DEFAULT_MIN_SCORE, load_reranker
from src.verify import (
    ALT_NLI_MODEL,
    DEFAULT_CONTRADICT_THRESHOLD,
    DEFAULT_ENTAIL_THRESHOLD,
    DEFAULT_NLI_MODEL,
    NLIVerifier,
)


load_dotenv()

st.set_page_config(
    page_title="RAG with Citation Verification",
    page_icon="🔍",
    layout="wide",
)

BADGE_STYLES = {
    "supported": ("SUPPORTED", "#0f5132", "#d1e7dd", "#badbcc"),
    "unsupported": ("UNSUPPORTED", "#664d03", "#fff3cd", "#ffecb5"),
    "contradicted": ("CONTRADICTED", "#842029", "#f8d7da", "#f5c2c7"),
}

SAMPLE_QUESTIONS = [
    "How much financial benefit is given per year under PM-KISAN and in how many installments?",
    "Which categories of pensioners and professionals are excluded from PM-KISAN?",
    "How are beneficiaries identified in Nagaland and Jharkhand?",
    "What is the GST rate applied to agricultural tractors in India?",
]


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder(model_name: str):
    return load_embed_model(model_name)


@st.cache_resource(show_spinner="Loading cross-encoder reranker...")
def get_reranker():
    return load_reranker()


@st.cache_resource(show_spinner="Loading NLI verification model...")
def get_verifier(model_name: str, entail_th: float, contradict_th: float):
    return NLIVerifier(
        model_name=model_name,
        entail_threshold=entail_th,
        contradict_threshold=contradict_th,
    )


@st.cache_resource(show_spinner="Building default PM-KISAN index...")
def get_default_kb(embed_model_name: str):
    embed_model = get_embedder(embed_model_name)
    if DEFAULT_INDEX_PATH.exists() and DEFAULT_CHUNKS_PATH.exists():
        index, chunks = load_index(DEFAULT_INDEX_PATH, DEFAULT_CHUNKS_PATH)
        return {"chunks": chunks, "index": index, "embed_model": embed_model}
    if DEFAULT_PDF_PATH.exists():
        return build_rag_knowledge_base(pdf_path=DEFAULT_PDF_PATH, embed_model=embed_model)
    return None


@st.cache_resource(show_spinner="Indexing uploaded PDF...")
def index_uploaded_pdf(pdf_bytes: bytes, chunk_size: int, overlap: int, embed_model_name: str):
    embed_model = get_embedder(embed_model_name)
    return build_rag_knowledge_base(
        pdf_bytes=pdf_bytes,
        chunk_size=chunk_size,
        overlap=overlap,
        embed_model=embed_model,
    )


def render_claim_card(idx: int, claim_info: dict) -> None:
    label = claim_info["label"]
    tag, text_color, bg_color, border_color = BADGE_STYLES.get(
        label, ("UNSUPPORTED", "#664d03", "#fff3cd", "#ffecb5")
    )
    cites = ", ".join(f"[{c}]" for c in claim_info["citations"]) or "None"
    page_txt = f"Page {claim_info['best_page']}" if claim_info["best_page"] else "No page"
    conf_pct = f"{claim_info['confidence'] * 100:.1f}%"

    st.markdown(
        f"""
        <div style="border:1px solid {border_color}; background:{bg_color}; color:{text_color};
                    padding:12px 16px; border-radius:10px; margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                <span style="font-weight:700; font-size:0.85rem; letter-spacing:0.04em;">
                    CLAIM #{idx} • {tag} ({conf_pct})
                </span>
                <span style="font-size:0.85rem; font-weight:600;">
                    Citations: {cites} • {page_txt}
                </span>
            </div>
            <div style="font-size:1rem; line-height:1.45; color:#1f2937;">
                {claim_info['claim']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if claim_info.get("warnings"):
        for w in claim_info["warnings"]:
            st.warning(w, icon="⚠️")

    scores = claim_info.get("scores", {})
    with st.expander(
        f"Inspect source passage (Chunk [{claim_info.get('best_chunk_id')}], {page_txt}) "
        f"— Entail: {scores.get('entailment', 0):.2f} | "
        f"Neutral: {scores.get('neutral', 0):.2f} | "
        f"Contradict: {scores.get('contradiction', 0):.2f}"
    ):
        if claim_info.get("source_text"):
            st.info(claim_info["source_text"])
        else:
            st.caption("No matching chunk text available for this claim.")


def main() -> None:
    st.title("🔍 RAG with Citation Verification")
    st.caption(
        "Every generated answer is decomposed into atomic claims and verified "
        "against its cited PDF passage using Natural Language Inference (NLI)."
    )

    with st.sidebar:
        st.header("1. Document Source")
        uploaded_file = st.file_uploader(
            "Upload any PDF (optional — defaults to PM-KISAN Guidelines)",
            type=["pdf"],
        )
        chunk_size = st.slider("Chunk size (chars)", 400, 1200, 800, step=100)
        overlap = st.slider("Chunk overlap (chars)", 50, 300, 150, step=50)

        st.header("2. Retrieval & LLM")
        embed_model_name = st.selectbox(
            "Embedding model",
            [DEFAULT_EMBED_MODEL, "BAAI/bge-small-en-v1.5"],
            index=0,
        )
        top_k = st.slider("Top-K chunks", 2, 10, 5)
        use_rerank = st.checkbox("Use Cross-Encoder Reranker", value=True)
        min_score = st.slider("Min retrieval score (abstention)", 0.05, 0.55, DEFAULT_MIN_SCORE, 0.05)

        provider = st.selectbox("LLM Provider", ["groq", "gemini"], index=0)
        if provider == "groq":
            llm_model = st.selectbox(
                "Groq Model",
                ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
                index=0,
            )
            env_present = bool(os.getenv("GROQ_API_KEY", "").strip())
            if not env_present:
                key_input = st.text_input("Groq API Key", type="password")
                if key_input:
                    os.environ["GROQ_API_KEY"] = key_input
        else:
            llm_model = st.selectbox(
                "Gemini Model",
                ["gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-flash-latest"],
                index=0,
            )
            env_present = bool(os.getenv("GEMINI_API_KEY", "").strip())
            if not env_present:
                key_input = st.text_input("Gemini API Key", type="password")
                if key_input:
                    os.environ["GEMINI_API_KEY"] = key_input

        st.header("3. NLI Verifier")
        nli_model_name = st.selectbox(
            "NLI Model",
            [DEFAULT_NLI_MODEL, ALT_NLI_MODEL],
            index=0,
        )
        entail_th = st.slider("Entailment threshold", 0.30, 0.85, DEFAULT_ENTAIL_THRESHOLD, 0.05)
        contradict_th = st.slider(
            "Contradiction threshold", 0.30, 0.85, DEFAULT_CONTRADICT_THRESHOLD, 0.05
        )

    tab_qa, tab_eval = st.tabs(["Ask & Verify", "Evaluation Metrics"])

    with tab_qa:
        kb = None
        if uploaded_file is not None:
            kb = index_uploaded_pdf(uploaded_file.getvalue(), chunk_size, overlap, embed_model_name)
            st.success(f"Indexed uploaded PDF: **{uploaded_file.name}** ({len(kb['chunks'])} chunks)")
        else:
            kb = get_default_kb(embed_model_name)
            if kb is not None:
                st.info(
                    f"Using default document: **PM-KISAN Operational Guidelines** "
                    f"({len(kb['chunks'])} chunks indexed)"
                )
            else:
                st.warning("No default PDF found in `data/raw/pmkisan.pdf`. Please upload a PDF in the sidebar.")

        st.markdown("**Try a sample question:**")
        cols = st.columns(len(SAMPLE_QUESTIONS))
        for i, sample in enumerate(SAMPLE_QUESTIONS):
            if cols[i].button(sample[:48] + "...", key=f"sample_{i}", use_container_width=True):
                st.session_state["query_input"] = sample

        query = st.text_input(
            "Ask a question about the document:",
            key="query_input",
            placeholder="e.g., What is the monthly pension limit for exclusion under PM-KISAN?",
        )

        if st.button("Run Verified RAG", type="primary", disabled=(kb is None or not query.strip())):
            verifier = get_verifier(nli_model_name, entail_th, contradict_th)
            reranker = get_reranker() if use_rerank else None
            with st.spinner("Retrieving, generating citations, and verifying claims with NLI..."):
                result = run_verified_rag(
                    query=query,
                    index=kb["index"],
                    chunks=kb["chunks"],
                    embed_model=kb["embed_model"],
                    verifier=verifier,
                    provider=provider,
                    llm_model=llm_model,
                    top_k=top_k,
                    min_score=min_score,
                    rerank=use_rerank,
                    reranker_model=reranker,
                )

            ver = result["verification"]
            gen = result["generation"]
            stats = ver["stats"]
            best_ret_score = max((h["score"] for h in result["retrieved"]), default=0.0)

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Best Retrieval Score", f"{best_ret_score:.3f}")
            m2.metric("Faithfulness", f"{stats['faithfulness'] * 100:.0f}%")
            m3.metric("Supported", stats["supported"])
            m4.metric("Unsupported", stats["unsupported"])
            m5.metric("Contradicted", stats["contradicted"])

            st.subheader("Verified Answer")
            if not gen["answered"]:
                st.warning(ver["verified_summary"])
            else:
                st.success(ver["verified_summary"])
                if stats["unsupported"] + stats["contradicted"] > 0:
                    with st.expander("Compare with unverified draft answer"):
                        st.write(ver["raw_summary"])

            if ver["claims"]:
                st.subheader("Claim-by-Claim Citation Verification")
                for idx, claim_info in enumerate(ver["claims"], start=1):
                    render_claim_card(idx, claim_info)

            st.subheader("Top Retrieved Source Chunks")
            for rank, hit in enumerate(result["retrieved"], start=1):
                rerank_txt = f" | Rerank: {hit['rerank_score']:.3f}" if "rerank_score" in hit else ""
                with st.expander(
                    f"#{rank} — Chunk [{hit['chunk_id']}] (Page {hit['page']}) "
                    f"| Cosine: {hit['score']:.3f}{rerank_txt}"
                ):
                    st.write(hit["text"])

    with tab_eval:
        eval_file = Path("data/eval/eval_results.json")
        if not eval_file.exists():
            st.info("Run `python src\\evaluate.py` to generate evaluation metrics.")
        else:
            data = json.loads(eval_file.read_text(encoding="utf-8"))
            st.subheader("Retrieval Performance (45 Answerable + 10 Out-of-Scope)")
            ret_df = pd.DataFrame([data["retrieval_dense"], data["retrieval_reranked"]])
            st.dataframe(ret_df, use_container_width=True)

            st.subheader("NLI Verifier Benchmark (24 Hand-Labeled Claim-Premise Pairs)")
            nli_rows = [
                {
                    "Setting": "Default (entail >= 0.50)",
                    "Accuracy": data["nli_benchmark_default"]["accuracy"],
                    "Hallucination Precision": data["nli_benchmark_default"]["hallucination_detector_precision"],
                    "Hallucination Recall": data["nli_benchmark_default"]["hallucination_detector_recall"],
                },
                {
                    "Setting": "Strict (entail >= 0.65)",
                    "Accuracy": data["nli_benchmark_strict"]["accuracy"],
                    "Hallucination Precision": data["nli_benchmark_strict"]["hallucination_detector_precision"],
                    "Hallucination Recall": data["nli_benchmark_strict"]["hallucination_detector_recall"],
                },
            ]
            st.dataframe(pd.DataFrame(nli_rows), use_container_width=True)

            if data.get("end_to_end"):
                e2e = data["end_to_end"]
                st.subheader("End-to-End RAG Before vs. After Verification")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Answer Accuracy", f"{e2e['answer_keyword_accuracy_raw'] * 100:.1f}%")
                c2.metric("OOS Abstention", f"{e2e['oos_abstention_accuracy'] * 100:.1f}%")
                c3.metric("Faithfulness", f"{e2e['faithfulness_rate'] * 100:.1f}%")
                c4.metric(
                    "Unverified Rate (Before -> After)",
                    f"{e2e['claim_flag_rate_before_filter'] * 100:.1f}% -> 0.0%",
                )


if __name__ == "__main__":
    main()
