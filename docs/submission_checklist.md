# CampusHelp AI — Pre-Submission Audit & Rubric Compliance Checklist

**Course**: CS 474: Introduction to Deep Learning  
**Instructor**: Dr. Mehul Kumar  
**Institution**: Indian Institute of Information Technology (IIIT) Bhagalpur  
**Total Evaluation Marks**: 100 / 100 Marks  
**Team**: Aastik Das & Jyoti

---

## 📋 Comprehensive 100-Mark Rubric Compliance Matrix

| Phase & Rubric Milestone | Weight | Deliverable Path / Artifact | Status | Owner |
| :--- | :---: | :--- | :---: | :---: |
| **Phase 1: Proposal & Feasibility** | **10 Marks** | `docs/proposal_2page.md`, `crawler/robots.py`, `config.py` | ✅ Verified | Aastik Das |
| **Phase 2: Data Pipeline & Baseline** | **10 Marks** | `ingestion/download_manager.py`, `ingestion/chunker.py`, `notebooks/01_data_eda_baseline.ipynb`, `admin/dashboard.py` | ✅ Verified | Jyoti |
| **Phase 3: Mid-Term Review & Model** | **20 Marks** | `rag/embeddings.py`, `rag/vector_store.py`, `rag/retriever.py`, `ui/chat_view.py`, `docs/midterm_slides.md` | ✅ Verified | Aastik Das |
| **Phase 4: Generative Engine & Guardrails** | *(Integrated)* | `rag/prompt_builder.py`, `rag/generator.py`, `rag/answer_guard.py`, `notebooks/02_llm_finetune_colab.ipynb` | ✅ Verified | Jyoti |
| **Phase 5: Technical Depth & Rigor** | **20 Marks** | `evaluation/questions.json` (200 QA), `evaluation/evaluate.py`, `data/reports/ablation_study.csv`, `data/reports/architecture_comparison.csv`, `tests/run_tests.py` (15/15 Pass) | ✅ Verified | Aastik Das |
| **Phase 5b: Working Deployment / Demo** | **15 Marks** | `app.py` (Multi-view: Student Chat + Admin Ingestion + BM25 Comparison), `ui/components.py` | ✅ Verified | Aastik & Jyoti |
| **Phase 6: Final Report & Code Quality** | **15 Marks** | `docs/project_report_IEEE.md` (8–10 page IEEE paper), `docs/architecture.md`, `docs/methodology.md`, `docs/presentation_outline.md`, `README.md` | ✅ Verified | Jyoti |
| **Phase 6b: Individual Contribution & Viva** | **10 Marks** | `docs/viva_questions.md` (36 technical Q&As), alternating Git history (Phases 1,3,5 Aastik; Phases 2,4,6 Jyoti) | ✅ Verified | Aastik & Jyoti |
| **TOTAL** | **100 Marks** | **All 6 Milestones Completed with Full Verification** | **100% COMPLETE** | Both |

---

## 🔍 Detailed Component Verification Checklist

### 1. Proposal & Feasibility (10/10 Marks)
- [x] 2-page formal project proposal in `docs/proposal_2page.md`.
- [x] Includes problem statement, motivation, scope, and technical roadmap.
- [x] Cites 5 peer-reviewed research papers (Lewis et al. 2020, Karpukhin et al. 2020, Gao et al. 2023, Shuster et al. 2021, Jiang et al. 2023).
- [x] Clear work split defined between Aastik Das and Jyoti.
- [x] Polite web crawler skeleton with 1.5s delay and `robots.txt` compliance in `crawler/robots.py`.

### 2. Data Pipeline & Baseline (10/10 Marks)
- [x] Multi-format document ingestion engine in `ingestion/download_manager.py`.
- [x] PDF text extractor with page tracking and scanned PDF detection in `ingestion/pdf_extractor.py`.
- [x] HTML text extractor with boilerplate cleaning in `ingestion/html_extractor.py`.
- [x] Sliding-window chunker with 800-character size and 120-character overlap in `ingestion/chunker.py`.
- [x] Document inventory tracker with SHA-256 deduplication in `data/reports/document_inventory.csv`.
- [x] Exploratory Data Analysis (EDA) notebook in `notebooks/01_data_eda_baseline.ipynb`.
- [x] Admin dashboard in `admin/dashboard.py` supporting manual PDF uploads and inventory inspection.

### 3. Mid-Term Review & Retrieval Model (20/20 Marks)
- [x] Dense embedding model using `sentence-transformers/all-MiniLM-L6-v2` in `rag/embeddings.py`.
- [x] L2 unit normalization applied to all vectors to enable exact inner product equivalence to cosine similarity.
- [x] FAISS CPU `IndexFlatIP` vector index in `rag/vector_store.py` with local persistence (`faiss_index.bin`, `chunks_meta.pkl`).
- [x] Dense semantic retriever with acceptance threshold filtering ($\tau = 0.40$) in `rag/retriever.py`.
- [x] Baseline lexical/BM25 matcher implemented for comparison.
- [x] Student chat UI in `ui/chat_view.py` with expandable citation badges.
- [x] 10-minute mid-term slide deck outline in `docs/midterm_slides.md`.

### 4. Generative Engine & Hallucination Guardrails
- [x] Grounded prompt builder enforcing zero-hallucination rules and citation syntax in `rag/prompt_builder.py`.
- [x] LLM generator using Google Gemini 1.5 Flash with offline diagnostic fallback in `rag/generator.py`.
- [x] AnswerGuard in `rag/answer_guard.py` validating citation IDs against retrieved chunks and auditing factual claims.
- [x] Standard institutional refusal engine for low-confidence or unanswerable queries.
- [x] Colab-ready fine-tuning notebook (`notebooks/02_llm_finetune_colab.ipynb`) with PEFT/LoRA instructions.

### 5. Technical Depth: Ablations & Architecture Comparison (20/20 Marks)
- [x] 200 curated institutional Q&A dataset in `evaluation/questions.json` across 6 categories (40 Academics, 35 Admissions, 35 Hostels, 30 Fees, 40 Out-of-Scope, 20 Adversarial).
- [x] Automated benchmark runner in `evaluation/evaluate.py` generating `data/reports/evaluation_report.csv`.
- [x] 3-way ablation study in `data/reports/ablation_study.csv` testing chunk size (400 vs 800 vs 1200), overlap (0 vs 60 vs 120), and threshold (0.30 vs 0.40 vs 0.50).
- [x] Comparison of 2 distinct architectures in `data/reports/architecture_comparison.csv` (Dense FAISS RAG vs BM25 Baseline).
- [x] Visual performance charts in `data/reports/evaluation_metrics.png` and `data/reports/architecture_comparison.png`.
- [x] Automated unit test suite with 15 passing tests (100% pass rate) in `tests/run_tests.py`.

### 6. Working Deployment & Demo (15/15 Marks)
- [x] Interactive Streamlit application (`app.py`) running locally on `localhost:8501`.
- [x] Student Chat view with suggestion chips, low-latency streaming, and verified source citations.
- [x] Admin dashboard view for uploading documents and viewing crawler inventory.
- [x] Side-by-side comparison toggle demonstrating Dense RAG vs BM25 Baseline responses in real time.
- [x] Clear academic disclaimers for CS 474.

### 7. Final Report & Code Quality (15/15 Marks)
- [x] Formal 8–10 page IEEE conference format final report in `docs/project_report_IEEE.md`.
- [x] Contains abstract, keywords, 9 structured sections, mathematical formulas, evaluation tables, and IEEE references.
- [x] System architecture specification with Mermaid diagrams in `docs/architecture.md`.
- [x] Mathematical methodology specification in `docs/methodology.md`.
- [x] Comprehensive root `README.md` with Windows PowerShell setup instructions.
- [x] Modular, well-documented, clean code following PEP 8.

### 8. Individual Contribution & Viva (10/10 Marks)
- [x] 36 technical viva questions and detailed answers in `docs/viva_questions.md`.
- [x] Balanced 50/50 work division:
  - **Aastik Das**: Phases 1, 3, 5 (Proposal, FAISS Vector Store, 200 QA Benchmark, Ablations, Pytest Suite).
  - **Jyoti**: Phases 2, 4, 6 (Ingestion, Chunking, AnswerGuard, Streamlit Admin, IEEE Final Report).
- [x] Alternating Git commits and PR merges clearly demonstrating individual contributions.

