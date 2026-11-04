# CampusHelp AI — System Architecture & Technical Specifications

**Course**: CS 474: Introduction to Deep Learning  
**Institution**: Indian Institute of Information Technology (IIIT) Bhagalpur  
**Authors**: Aastik Das & Jyoti  
**Evaluation Rubric Target**: 100 / 100 Marks (All 6 Phases)

---

## 1. System Overview

CampusHelp AI is an official-document-grounded Retrieval-Augmented Generation (RAG) system engineered specifically for IIIT Bhagalpur (`https://www.iiitbh.ac.in/`). It addresses the high administrative burden of student enquiries regarding admissions, academic regulations, fee schedules, hostel amenities, and examination rules by guaranteeing 100% cited, verifiable responses and strictly refusing out-of-scope or unverified queries.

```mermaid
flowchart TD
    subgraph Data Layer
        A[Official Website iiitbh.ac.in] -->|Polite Crawler: 1.5s delay| B[Raw Storage: data/raw/]
        C[Admin Manual PDF Upload] --> B
        B --> D[PyMuPDF / BeautifulSoup Extractor]
        D --> E[Sliding-Window Chunker: 800 chars / 120 overlap]
        E --> F[Processed Chunks: data/processed/chunks.json]
    end

    subgraph RAG & Search Layer
        F --> G[SentenceTransformer: all-MiniLM-L6-v2]
        G -->|L2 Normalization| H[FAISS Vector Store: IndexFlatIP]
        H --> I[(faiss_index.bin + chunks_meta.pkl)]
    end

    subgraph Inference & Guardrails Layer
        U[Student User Query] --> J[Retriever: Threshold tau=0.40]
        I --> J
        J -->|Top-K Context Chunks| K[Strict Prompt Builder]
        K --> L[LLM Generator: Gemini 1.5 Flash]
        L --> M[AnswerGuard: Factual & Citation Auditor]
        M -->|Passed| N[Verified Response + Source Badges]
        M -->|Failed / Uncited| O[Standardized Institutional Refusal]
    end

    subgraph Presentation Layer
        N --> P[Streamlit Student Chat UI]
        O --> P
        I --> Q[Admin Analytics & Inventory Dashboard]
    end
```

---

## 2. Component Deconstruction

### 2.1 Ingestion & Crawling Pipeline
* **Polite Web Crawler (`crawler/robots.py`, `crawler/discover.py`)**:
  * Respects `robots.txt` directives with minimum 1.5-second request throttling.
  * Strict domain whitelist boundary: `https://www.iiitbh.ac.in/*`. All external URLs and non-HTML/PDF MIME types are discarded.
  * Category classifier tags URLs into Academic, Admission, Hostel, Fee, or General.
* **Extraction Engine (`ingestion/pdf_extractor.py`, `ingestion/html_extractor.py`)**:
  * **PDFs**: Page-by-page extraction using PyMuPDF (`fitz`), preserving `page_number` and `total_pages`. Flags scanned pages (< 50 chars/page).
  * **HTML**: Cleans navigation banners, headers, footers, scripts, and CSS using BeautifulSoup4; extracts clean body prose and table text.
  * **Deduplication**: Generates SHA-256 content hashes in `data/reports/document_inventory.csv` to ensure identical documents are never ingested twice.
* **Sliding-Window Chunker (`ingestion/chunker.py`)**:
  * Splits documents into segments of $L = 800$ characters with an overlap of $\Delta = 120$ characters.
  * Boundary-aware splitting ensures sentences are never truncated mid-phrase.
  * Every chunk embeds structured metadata: `chunk_id`, `document_title`, `source_url`, `page_number`, `sha256`, and `timestamp`.

### 2.2 Semantic Vector Search (FAISS CPU)
* **Embedding Model (`rag/embeddings.py`)**:
  * Employs `sentence-transformers/all-MiniLM-L6-v2` producing dense vectors $d \in \mathbb{R}^{384}$.
  * Applies **L2 unit-norm normalization** on all vector outputs:
    $$\hat{v} = \frac{v}{\|v\|_2} \implies \|\hat{v}\|_2 = 1.0$$
* **Index Design (`rag/vector_store.py`)**:
  * Utilizes `faiss.IndexFlatIP` (Exact Inner Product).
  * For L2-normalized vectors, Inner Product is algebraically identical to Cosine Similarity:
    $$\langle \hat{q}, \hat{d} \rangle = \frac{q \cdot d}{\|q\|_2 \|d\|_2} = \cos(\theta)$$
  * Serialized locally to `data/index/faiss_index.bin` and `data/index/chunks_meta.pkl`.
* **Retriever Engine (`rag/retriever.py`)**:
  * Implements threshold-gated retrieval ($\tau = 0.40$ minimum similarity score).
  * Chunks falling below $\tau$ are filtered out before context injection.
  * Implements fallback lexical keyword/BM25 matcher for baseline comparative evaluation.

### 2.3 Generation & Hallucination Guardrails
* **Prompt Engineering (`rag/prompt_builder.py`)**:
  * Zero-shot strict grounding system prompt.
  * Forces the generator to construct claims solely using supplied context tokens.
  * Requires every claim to append an explicit bracketed citation ID: `[Source: DOC-XX-P#]`.
* **LLM Engine (`rag/generator.py`)**:
  * Google Gemini 1.5 Flash via `google-genai` SDK ($T=0.1$ temperature for maximum determinism).
  * Features a robust offline diagnostic mock fallback for CI/CD and offline evaluation.
* **Safety & Citation Auditor (`rag/answer_guard.py`)**:
  * **Citation Validator**: Scans generated response for all `[Source: ...]` markers and verifies that each cited ID exists in the retrieved context set. Uncited sources trigger rejection.
  * **Factual Claim Auditor**: Verifies that sentences with factual assertions are anchored by adjacent citations.
  * **Standard Institutional Refusal Engine**: When no relevant context is retrieved ($\text{sim} < \tau$) or when the query is unanswerable from official records, emits the standardized refusal notice:
    > *"I apologize, but this information is not available in the official IIIT Bhagalpur records crawled. Please consult the academic section or email info@iiitbh.ac.in."*

---

## 3. Query Execution Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Student as Student User
    participant UI as Streamlit UI (app.py)
    participant Ret as Dense Retriever (retriever.py)
    participant FAISS as FAISS Index (IndexFlatIP)
    participant Prompt as Prompt Builder (prompt_builder.py)
    participant Gen as Gemini 1.5 Flash (generator.py)
    participant Guard as AnswerGuard (answer_guard.py)

    Student->>UI: Enters query ("What is B.Tech CSE tuition fee?")
    UI->>Ret: retrieve(query, top_k=5)
    Ret->>FAISS: Search query embedding (tau >= 0.40)
    FAISS-->>Ret: Top-5 normalized chunks + similarity scores
    alt No chunks pass tau >= 0.40
        Ret-->>UI: Empty context
        UI->>Guard: format_refusal()
        Guard-->>UI: Official Standard Refusal Notice
        UI-->>Student: Displays Refusal + Helpdesk Contact
    else Chunks retrieved
        Ret-->>UI: Top chunks [CHUNK-001, CHUNK-004]
        UI->>Prompt: build_grounded_prompt(query, chunks)
        Prompt-->>Gen: Strict Grounded System Prompt + Context
        Gen-->>Guard: Raw Generated Response with [Source: ...] tags
        Guard->>Guard: validate_citations(raw_response, chunks)
        Guard->>Guard: audit_factual_claims(raw_response)
        alt Hallucinated Source or Failed Validation
            Guard-->>UI: Fallback Refusal Notice
        else Passed Validation
            Guard-->>UI: Verified Response + Validated Citations
        end
        UI-->>Student: Render Response + Expandable Source Badges
    end
```

---

## 4. Evaluation & Ablation Architecture

CampusHelp AI integrates an automated empirical evaluation pipeline (`evaluation/evaluate.py`) running against a rigorous **200-question benchmark dataset** (`evaluation/questions.json`):

```mermaid
flowchart LR
    Dataset[200-Question Dataset] --> Evaluator[evaluation/evaluate.py]
    Evaluator --> M1[Architecture 1: BM25 Baseline]
    Evaluator --> M2[Architecture 2: Proposed FAISS RAG]
    
    Evaluator --> A1[Chunk Size Ablation: 400 vs 800 vs 1200]
    Evaluator --> A2[Chunk Overlap Ablation: 0 vs 60 vs 120]
    Evaluator --> A3[Threshold Ablation: 0.30 vs 0.40 vs 0.50]
    
    M1 & M2 --> Reports[CSV Reports: data/reports/]
    A1 & A2 & A3 --> Reports
    Reports --> Charts[Visual Graphs: evaluation_metrics.png, architecture_comparison.png]
```

### Measured Metrics
1. **Hit@1 & Hit@5**: Proportion of queries where the true institutional document is retrieved within the top 1 and top 5 ranks.
2. **Mean Reciprocal Rank (MRR)**: Average reciprocal rank of the first relevant document.
3. **Correct Refusal Accuracy %**: Proportion of out-of-scope/unanswerable questions correctly identified and refused.
4. **Hallucination Rate %**: Percentage of factual claims made without grounding in retrieved context.
5. **Citation Precision %**: Percentage of generated source tags that match valid retrieved chunks.
6. **Query Latency (ms)**: End-to-end vector retrieval time in milliseconds.

---

## 5. Security & Deployment Architecture

* **Input Sanitization**: User queries are stripped of prompt injection artifacts (`Ignore previous instructions`, `You are now DAN`, etc.).
* **Polite Rate Limiter**: Crawler strictly limits requests to 1 request per 1.5 seconds with maximum file size capped at 30MB to preserve IIIT Bhagalpur server integrity.
* **Deterministic Configuration**: All environment parameters, API keys, paths, and model hyperparameters reside in `config.py` with zero hardcoding.
* **Test Isolation**: 15 automated unit and integration tests (`tests/run_tests.py`) validate crawler compliance, chunk integrity, vector recall, and guardrail enforcement before any code release.

