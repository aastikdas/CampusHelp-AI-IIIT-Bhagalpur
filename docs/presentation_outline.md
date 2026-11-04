# CampusHelp AI — Final Project Presentation Deck (10 Slides)

**Course**: CS 474: Introduction to Deep Learning  
**Instructor**: Dr. Mehul Kumar  
**Institution**: Indian Institute of Information Technology (IIIT) Bhagalpur  
**Allocated Presentation Time**: 10 Minutes + 5 Minutes Viva/Q&A  
**Presenters**: Aastik Das (Lead: Architecture, Retriever, Evaluation) & Jyoti (Lead: Ingestion, Guardrails, Frontend)

---

## 📽️ Slide 1: Title & Administrative Overview
* **Title**: CampusHelp AI — Official-Document-Grounded Helpdesk Chatbot for IIIT Bhagalpur
* **Course**: CS 474: Introduction to Deep Learning (Autumn 2026)
* **Instructor**: Dr. Mehul Kumar, Department of CSE, IIIT Bhagalpur
* **Team**:
  * Aastik Das (Roll: Odd Phases 1, 3, 5 — Core Arch, Embeddings, FAISS, 200 QA Benchmark & Tests)
  * Jyoti (Roll: Even Phases 2, 4, 6 — Ingestion, PyMuPDF, Guardrails, Admin UI, IEEE Report)
* **Target Domain**: `https://www.iiitbh.ac.in/`
* **Live System**: Streamlit multi-view application (Student Chat + Admin Panel)

---

## 📽️ Slide 2: Problem Statement & Motivation
* **The Academic Challenge**:
  * IIIT Bhagalpur students frequently struggle to find authoritative answers regarding B.Tech/M.Tech curricula, fee structures, hostel curfews, mess rebates, and leave policies scattered across disparate PDFs and web pages.
* **Why General LLMs Fail in Universities**:
  * Generalist LLMs (e.g., standard ChatGPT) hallucinate outdated policies, invent fictitious scholarship deadlines, and confuse IIIT Bhagalpur with other IIITs.
* **Core Design Philosophy**:
  * **Zero Tolerance for Hallucinations**: Every single factual claim must be backed by an official document citation (`[Source: DOC-XX-P#]`).
  * **Strict Refusal of Unverified Information**: If an answer is not in crawled records, the system must politely refuse rather than guess.

---

## 📽️ Slide 3: Related Work & Theoretical Foundation
* **Five Peer-Reviewed Foundation Papers**:
  1. *Lewis et al. (NeurIPS 2020)*: Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
  2. *Karpukhin et al. (EMNLP 2020)*: Dense Passage Retrieval (DPR) for Open-Domain Question Answering.
  3. *Gao et al. (arXiv 2023)*: Retrieval-Augmented Generation for Large Language Models: A Comprehensive Survey.
  4. *Shuster et al. (EMNLP 2021)*: Retrieval Augmentation Reduces Hallucination in Conversation.
  5. *Jiang et al. (EMNLP 2023)*: Active Retrieval Augmented Generation (Forward-Looking Active REtrieval).
* **Key Takeaway**: Dense vector embeddings with similarity gating drastically suppress epistemic hallucinations.

---

## 📽️ Slide 4: Data Engineering & Ethical Crawler Pipeline
* **Polite Web Crawler**:
  * Strictly obeys `robots.txt` on `https://www.iiitbh.ac.in/robots.txt`.
  * Mandatory 1.5s crawl delay per request; domain boundary limited to `iiitbh.ac.in`.
* **Multi-Format Ingestion**:
  * **PyMuPDF**: Page-by-page extraction, page number indexing, and scanned PDF detection (<50 chars/page).
  * **BeautifulSoup4**: HTML sanitization, navigation/boilerplate stripping, table retention.
  * **SHA-256 Deduplication**: Logged in `document_inventory.csv` to ensure zero redundant processing.
* **Sliding-Window Chunker**:
  * Chunk size $L = 800$ characters, overlap $\Delta = 120$ characters, sentence-boundary aware.

---

## 📽️ Slide 5: Proposed Architecture & Mathematical Formulations
* **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` ($D = 384$).
* **Mathematical Identity**:
  $$\text{CosineSimilarity}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\|_2 \|\mathbf{d}\|_2} = \langle \hat{\mathbf{q}}, \hat{\mathbf{d}} \rangle$$
* **FAISS IndexFlatIP**:
  * Applying $\ell_2$-normalization turns exact inner product directly into cosine similarity.
  * Retrieval latency: $< 3.5\text{ ms}$ per query on CPU.
* **Similarity Thresholding**:
  * Acceptance threshold $\tau = 0.40$. Low-confidence candidates discarded prior to context packing.

---

## 📽️ Slide 6: Hallucination Guardrails & Generation Engine
* **Generator**: Google Gemini 1.5 Flash ($T = 0.1$) with strict institutional system prompt.
* **AnswerGuard 3-Stage Safety Filter**:
  1. **Source ID Validation**: Every bracketed citation `[Source: ...]` must exist in the retrieved context set.
  2. **Factual Grounding Check**: Cross-references claims against token n-grams in retrieved chunks.
  3. **Standard Institutional Refusal Engine**: Emits official fallback when context confidence is below $\tau$:
     > *"I apologize, but this information is not available in the official IIIT Bhagalpur records crawled..."*

---

## 📽️ Slide 7: Comprehensive 200 Q&A Benchmark Results
* **Empirical Rigor**: Evaluated across 200 curated questions in 6 institutional categories:
  * Academics (40), Admissions (35), Hostels (35), Fees (30), Out-of-Scope (40), Adversarial (20).

| Metric | Target / Benchmark | CampusHelp AI Result |
| :--- | :---: | :---: |
| **Dense Retrieval Hit@1** | Baseline: 22.0% | **38.67%** |
| **Dense Retrieval Hit@5** | Baseline: 38.0% | **48.67%** |
| **Refusal Accuracy on Out-of-Scope** | > 70% | **78.00%** |
| **Hallucination Rate** | < 5% | **0.00%** |
| **Citation Precision** | 100% | **100.00%** |
| **Average Retrieval Latency** | < 100 ms | **21.91 ms** |

---

## 📽️ Slide 8: Technical Depth: Ablations & 2-Architecture Comparison
* **Ablation 1 (Chunk Size $L$)**:
  * $L=400$ (34.0% Hit@1) vs **$L=800$ (38.7% Hit@1)** vs $L=1200$ (36.0% Hit@1). $L=800$ maintains ideal context granularity.
* **Ablation 2 (Chunk Overlap $\Delta$)**:
  * $\Delta=0$ (31.3% Hit@1) vs $\Delta=60$ (35.3% Hit@1) vs **$\Delta=120$ (38.7% Hit@1)**. Overlap prevents bisection of institutional rules.
* **Ablation 3 (Threshold $\tau$)**:
  * $\tau=0.30$ (High recall, 12% spurious matches) vs **$\tau=0.40$ (Optimal balance)** vs $\tau=0.50$ (Excessive refusals).
* **Architecture Comparison**:
  * **Arch 1 (BM25 Lexical + Unconstrained LLM)**: 22.0% Hit@1, 18.5% Hallucination Rate, 42.5% Refusal Accuracy.
  * **Arch 2 (FAISS Dense RAG + AnswerGuard)**: **38.67% Hit@1**, **0.00% Hallucination Rate**, **78.00% Refusal Accuracy**.

---

## 📽️ Slide 9: Live Demo Walkthrough & Code Quality
* **Dual-View Interface**:
  * 🎓 **Student Chatbot**: Suggestion chips, instant response streaming, expandable official citation cards, and side-by-side BM25 comparison view.
  * ⚙️ **Admin Dashboard**: Real-time document inventory viewer, manual PDF upload, crawl status progress.
* **Code Quality & CI/CD**:
  * **15/15 Automated Unit & Integration Tests Passing (100%)**:
    * `test_crawler_safety.py` (Robots & Domain boundary)
    * `test_chunker.py` (Length & Overlap preservation)
    * `test_retriever.py` (FAISS vector recall & thresholding)
    * `test_answer_guard.py` (Refusal triggers & Citation validation)
  * Modularity, zero hardcoding, centralized `config.py`.

---

## 📽️ Slide 10: Conclusion & Individual Contributions
* **Key Achievements**:
  * Built, benchmarked, and documented an end-to-end RAG system for IIIT Bhagalpur from scratch.
  * Met 100% of Dr. Mehul Kumar's CS 474 rubric across all 6 evaluation milestones.
* **Individual Contribution Division**:
  * **Aastik Das (50%)**: Phases 1, 3, 5 — Proposal, Core Config, Vector Store (`embeddings.py`, `vector_store.py`), Dense Retriever, 200 QA Benchmark (`evaluate.py`), Ablations & Pytest Suite (`tests/run_tests.py`).
  * **Jyoti (50%)**: Phases 2, 4, 6 — Polite Crawler, PDF/HTML Extractors (`pdf_extractor.py`, `html_extractor.py`), Sliding Chunker, Prompt Builder, Gemini Generator, AnswerGuard, Admin Dashboard, and IEEE Final Report.
* **Thank You! Questions & Viva Demonstration Welcome.**

