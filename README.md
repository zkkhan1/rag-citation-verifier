# RAG with Citation Verification

![CI](https://github.com/zkkhan1/rag-citation-verifier/actions/workflows/ci.yml/badge.svg)
![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-009688.svg)

A hallucination-aware **Retrieval-Augmented Generation (RAG)** system over long PDFs that decomposes every generated answer into atomic factual claims, cites exact source chunk IDs and page numbers, and verifies each claim against its cited passage using **Natural Language Inference (NLI)**.

Default knowledge base: **PM-KISAN Operational Guidelines (12 pages)** — with full support for uploading any custom PDF (e.g., university regulations, policy manuals, research papers) directly in the Streamlit UI.

---

## Architecture

```mermaid
flowchart LR
    A["PDF Document\n(PyMuPDF)"] --> B["Overlapping Chunks\n(800 chars, 150 overlap\n+ Page Metadata)"]
    B --> C["Embeddings\n(all-MiniLM-L6-v2)"]
    C --> D["FAISS IndexFlatIP\n(Cosine Similarity)"]
    Q["User Question"] --> D
    D -->|"Top-15 Candidates"| R["Cross-Encoder Reranker\n(ms-marco-MiniLM-L-6-v2)"]
    R -->|"Top-5 Chunks"| G{"Best Score >= 0.25?"}
    G -->|"No"| X["Abstain:\nNot found in document"]
    G -->|"Yes"| L["LLM Generator (Groq / Gemini)\nStrict JSON: Claims + [chunk_id]"]
    L --> V["NLI Verifier\n(nli-deberta-v3-xsmall)\n+ Numeric/Negation Guard"]
    V --> S["SUPPORTED (Green)"]
    V --> U["UNSUPPORTED (Amber)"]
    V --> K["CONTRADICTED (Red)"]
```

---

## Key Features

- **Page-Preserving Ingestion (`src/ingest.py`)**: Extracts text with PyMuPDF (`pymupdf`), normalizes whitespace, checks text quality against scanned/garbled PDFs, and chunks near sentence boundaries (~800 chars, 150 overlap) so every premise fits comfortably within the NLI model's 512-token limit.
- **Two-Stage Retrieval (`src/embed.py`, `src/retrieve.py`)**: L2-normalized `all-MiniLM-L6-v2` embeddings indexed with `faiss.IndexFlatIP`, paired with an optional `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker and a low-score abstention gate (`min_score = 0.25`).
- **Structured Citation Generation (`src/generate.py`)**: Supports both **Groq** (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`) and **Google Gemini** (`gemini-3.5-flash-lite`, `gemini-3.5-flash`) via JSON mode, returning atomic claims mapped to verified chunk IDs and abstaining when context is insufficient.
- **NLI Claim Verification (`src/verify.py`)**: Evaluates `(premise = cited chunk, hypothesis = claim)` with `cross-encoder/nli-deberta-v3-xsmall` (and optional `cross-encoder/nli-deberta-v3-small`), using **sentence sub-window scoring**, multi-chunk fallback, tunable entailment/contradiction thresholds, and a numeric/negation consistency guard.
- **Interactive Streamlit App (`app.py`)**: Upload any PDF or query the PM-KISAN guidelines, inspect claim-level badges (`SUPPORTED` / `UNSUPPORTED` / `CONTRADICTED`), view NLI probabilities + page citations, and browse the evaluation dashboard.

---

## Evaluation Results (PM-KISAN Operational Guidelines)

Evaluated using [`src/evaluate.py`](src/evaluate.py) across **55 ground-truth questions** (45 answerable across pages 1–12 + 10 out-of-scope trap questions in [`data/eval/eval_questions.json`](data/eval/eval_questions.json)) and **24 hand-labeled claim–premise pairs** ([`data/eval/nli_claim_benchmark.json`](data/eval/nli_claim_benchmark.json)).

### 1. Retrieval Performance (Top-5)

| Method | Chunk Recall@5 | Page Recall@5 | MRR |
| :--- | :---: | :---: | :---: |
| Dense FAISS (`all-MiniLM-L6-v2`) | 95.56% | 95.56% | 0.7941 |
| **FAISS + Cross-Encoder Reranker (`ms-marco-MiniLM-L-6-v2`)** | **97.78%** | **97.78%** | **0.9407** |

### 2. NLI Verifier Benchmark (24 Hand-Labeled Claim–Premise Pairs)

| Setting | Overall Accuracy | Supported F1 | Contradicted F1 | Unsupported F1 | Hallucination Precision / Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Default (`entail >= 0.50`, `contradict >= 0.55`)** | **95.83%** (23/24) | **1.000** | **0.941** | **0.933** | **100.0% / 100.0%** |
| Strict (`entail >= 0.65`, `contradict >= 0.55`) | 91.67% (22/24) | 0.933 | 0.941 | 0.875 | 94.1% / 100.0% |

### 3. End-to-End RAG Before vs. After Verification (55 Questions, Groq `openai/gpt-oss-20b`)

| Metric | Result |
| :--- | :---: |
| Out-of-Scope Abstention Accuracy (10 trap questions) | **100.0%** (10/10) |
| Raw Draft Answer Keyword Accuracy (45 answerable) | **83.70%** |
| Verified-Only Answer Keyword Accuracy | **67.04%** |
| Total Claims Evaluated | **80** (56 Supported, 7 Unsupported, 17 Contradicted) |
| Claim Faithfulness Rate | **70.00%** |
| Unverified / Flagged Claim Rate (Before Filter → After Filter) | **30.00% → 0.00%** |

---

## Engineering Challenges Addressed

1. **NLI 512-Token Limit & Multi-Topic Chunks**: Chunking at ~800 characters (~150–200 tokens) avoids truncation, while **sub-window premise scoring** (`_premise_windows` in [`src/verify.py`](src/verify.py)) evaluates 1-to-2-sentence slices inside a chunk so unrelated surrounding clauses don't dilute entailment.
2. **Paraphrase Sensitivity vs. Strictness**: Comparing `entail >= 0.50` vs `0.65` shows that overly high thresholds reject valid heavy paraphrases (e.g., *"two weeks"* → *"14 days"*).
3. **Numbers & Negations**: NLI models can miss subtle numeric edits (`Rs. 6000` vs `Rs. 12000`) or double negations (*"exempt from exclusion"*). A lightweight numeric/negation guard flags conflicting numbers while avoiding false rejections when the source uses word numbers.
4. **Two-Tier Out-of-Scope Abstention**: Shared domain keywords (e.g., `"PM-KISAN"` or `"PMFBY"` in out-of-scope queries) bypass simple cosine cutoffs (`40%` caught by `min_score = 0.25` alone); combining the retrieval gate with a strict context-only JSON prompt raises abstention accuracy to **100%**.

---

## Project Structure

```text
rag-citation-verifier/
├── app.py                              # Streamlit interactive UI & evaluation dashboard
├── requirements.txt                    # Python dependencies
├── .streamlit/config.toml              # Streamlit theme & server config
├── .github/workflows/ci.yml            # GitHub Actions CI for unit tests
├── data/
│   └── eval/
│       ├── eval_questions.json         # 55 ground-truth QA pairs (45 in-scope + 10 OOS)
│       ├── nli_claim_benchmark.json    # 24 hand-labeled claim-premise pairs
│       └── eval_results.json           # Saved benchmark metrics
├── notebooks/
│   └── rag_walkthrough.ipynb           # Step-by-step interactive notebook
├── src/
│   ├── __init__.py
│   ├── first_test.py                   # Initial semantic similarity sanity check
│   ├── ingest.py                       # PDF extraction (PyMuPDF) & overlapping chunking
│   ├── embed.py                        # SentenceTransformer embeddings & FAISS IndexFlatIP
│   ├── retrieve.py                     # Top-k retrieval, reranking & low-score abstention
│   ├── generate.py                     # Groq & Gemini JSON-cited answer generation
│   ├── verify.py                       # Claim splitting, NLI scoring & numeric/negation guard
│   ├── pipeline.py                     # Unified Retrieve -> Generate -> Verify orchestrator
│   └── evaluate.py                     # Automated retrieval, NLI & end-to-end evaluation
└── tests/
    └── test_pipeline.py                # Fast offline unit tests (unittest)
```

---

## Quickstart (Windows PowerShell)

### 1. Clone & Activate Virtual Environment

```powershell
git clone https://github.com/zkkhan1/rag-citation-verifier.git
cd rag-citation-verifier
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Keys

Create a `.env` file in the project root (already git-ignored):

```env
GROQ_API_KEY=your_groq_key_here
GEMINI_API_KEY=your_gemini_key_here
```

### 3. Add a PDF & Build the Index

Place your PDF at `data\raw\pmkisan.pdf` (or upload any PDF directly in the Streamlit UI):

```powershell
python src\ingest.py
python src\embed.py
python src\retrieve.py "How much financial benefit is given per year under PM-KISAN?" --rerank
```

### 4. Run Generation, Verification, Tests & Evaluation

```powershell
python src\generate.py --provider groq
python src\verify.py
python -m unittest discover -s tests -v
python src\evaluate.py --provider groq
```

### 5. Launch the Streamlit App

```powershell
streamlit run app.py
```

---

## Deployment (Streamlit Community Cloud / Hugging Face Spaces)

1. Push the repository to GitHub (already configured).
2. On **Streamlit Community Cloud**, select `zkkhan1/rag-citation-verifier`, branch `main`, main file `app.py`.
3. Add `GROQ_API_KEY` / `GEMINI_API_KEY` under **App Settings → Secrets** (or enter a key in the app sidebar at runtime).
4. Users can upload any PDF directly from the sidebar if `data/raw/pmkisan.pdf` is not bundled in the repository.

---

## Limitations & Future Work

- **Scanned PDFs**: PyMuPDF extracts embedded text; scanned image PDFs require an OCR preprocessing step (e.g., Tesseract / PaddleOCR).
- **Double Negations in Legal Clauses**: Legal phrasing like *"excluding Multi Tasking Staff from exclusions"* remains challenging for compact NLI checkpoints; larger cross-encoders (`nli-deberta-v3-base`) or clause-rewriting can reduce false contradictions.
- **Planned Extensions**: Cross-lingual retrieval (Kannada / Hindi queries over English policy PDFs) and offline small-language-model inference.
