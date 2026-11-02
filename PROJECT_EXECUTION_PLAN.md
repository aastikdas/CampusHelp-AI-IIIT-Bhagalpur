# CampusHelp AI — Master Project Engineering Blueprint & 100-Mark Rubric Alignment

> **Course**: **CS 474: Introduction to Deep Learning**  
> **Course Instructor**: **Dr. Mehul Kumar**  
> **Institution**: **Indian Institute of Information Technology Bhagalpur (Autumn 2026)**  
> **Project Title**: **Campus Helpdesk Chatbot with Retrieval-Augmented Generation (CampusHelp AI)**  
> **Team Members**:  
> - **Aastik Das** (Partner A — Odd Phases: 1, 3, 5)  
> - **Jyoti** (Partner B — Even Phases: 2, 4, 6)  
> **Evaluation Target**: **100 / 100 Marks**

---

## 🎯 1. Alignment with Dr. Mehul Kumar's 100-Mark Evaluation Rubric

Every single requirement from the official Major Project Assignment Sheet is mapped directly into our 6 phases:

| Rubric Component | Marks | Required Deliverables | Addressed in Phase & Owner | Exact Files / Artifacts Produced |
| :--- | :---: | :--- | :--- | :--- |
| **Proposal Quality & Feasibility** | **10** | 2-page proposal, problem statement, verified downloadable dataset, related work (5 papers), work split | **Phase 1** (Aastik) | `docs/proposal_2page.md`, `crawler/discover.py` |
| **Data Pipeline & Baseline** | **10** | Cleaned dataset, crawl inventory, EDA notebook, baseline retrieval model | **Phase 2** (Jyoti) | `ingestion/`, `data/reports/document_inventory.csv`, `notebooks/01_data_eda_baseline.ipynb` |
| **Mid-Term Review: Model + Results** | **20** | First full working model, initial results vs baseline, 10-min demo, slide deck | **Phase 3** (Aastik) | `rag/vector_store.py`, `app.py`, `docs/midterm_slides.md` |
| **Technical Depth & Ablations** | **20** | Comparison of ≥2 architectures, ablation studies (chunk size, overlap, thresholds), evaluation rigour | **Phase 5** (Aastik) | `evaluation/evaluate.py`, `data/reports/ablation_study.csv`, `data/reports/architecture_comparison.csv` |
| **Working Deployment / Demo** | **15** | Working end-to-end interactive demo (Streamlit app, citation of source passages, admin portal) | **Phase 4** (Jyoti) | `app.py`, `admin/dashboard.py`, `rag/answer_guard.py` |
| **Final Report & Code Hygiene** | **15** | IEEE conference format report (8–10 pages), repo hygiene, reproducibility, requirements | **Phase 6** (Jyoti) | `docs/project_report_IEEE.md`, `README.md`, `requirements.txt` |
| **Individual Contribution** | **10** | Weekly alternating Git commit history (both members), viva performance, peer evaluation | **All Phases** (Both) | Git Commit Log (Aastik & Jyoti), `docs/viva_questions.md` |
| **TOTAL** | **100** | **Complete Academic Deliverable** | | |

---

## 📅 2. Weekly Git Commit Timeline (Grading Compliance)

As mandated: *"Every team must maintain a Git repository with weekly commits from all members (commit history is graded)."*

Below is the **10-Week Commit Schedule** matching the course calendar:

```mermaid
timeline
    title 10-Week Major Project Commit Timeline (CS 474)
    Week 1 (Aastik) : Git repo init : Config & requirements : 2-Page Proposal with 5 papers
    Week 2 (Aastik) : Robots.txt parser : Polite crawler discovery : Streamlit base shell
    Week 3 (Jyoti) : Safe downloader & SHA-256 deduplication : PDF & HTML extractors
    Week 4 (Jyoti) : Sliding-window chunker : EDA Jupyter Notebook : Admin dashboard
    Week 5 (Aastik) : FAISS vector store : Semantic retriever : Mid-term 10-min slide deck
    Week 6 (Jyoti) : Gemini RAG generation : Strict institutional prompt : Offline fallback mode
    Week 7 (Jyoti) : Answer guardrails : Hallucination detection : Citation verification
    Week 8 (Aastik) : 200 Q&A benchmark dataset : Hit@K and precision metrics : Ablation study
    Week 9 (Aastik) : 2-Architecture comparison : Automated pytest test suite : Evaluation charts
    Week 10 (Jyoti) : IEEE 8-10 page final report : 35+ Viva Q&A guide : Presentation deck & v1.0.0
```

---

## 🤖 3. Antigravity AI Agent Protocol

When either **Aastik Das** or **Jyoti** prompts:
> *"I am Aastik Das, let's do Phase 1"* (or Phase 3, Phase 5)  
> **OR**  
> *"I am Jyoti, let's do Phase 2"* (or Phase 4, Phase 6)

Antigravity executes the following autonomous workflow:
1. **Verifies Role & Prerequisites**: Ensures the workspace is clean and prior phase files exist.
2. **Builds Full Deliverables**: Implements every file, class, notebook, and document specified for that phase without skipping steps.
3. **Executes Verifications**: Runs test suites, python sanity checks, or Streamlit validation commands.
4. **Prepares Handoff**: Gives exact git commands to commit under that person's name and push to GitHub so the other partner can pull.

---

## 🏗️ 4. Comprehensive Phase-by-Phase Execution Plan

---

### 🔹 PHASE 1: Proposal, Project Foundation, Crawler Discovery & Base App Shell
* **Single Owner**: **Aastik Das**
* **Rubric Weight**: Proposal Quality & Feasibility (10 Marks) + Foundation
* **Specific Deliverables**:
  1. **Academic 2-Page Proposal (`docs/proposal_2page.md`)**:
     - Problem Statement: Academic helpdesk RAG grounded in official IIIT Bhagalpur documents, refusing when unsure.
     - Dataset Verification: List of verified public downloadable sections from `https://www.iiitbh.ac.in/` (Curriculum, Hostels, Ordinances, Forms, Admissions).
     - Related Work: Synthesis of **5 peer-reviewed research papers** on RAG, Dense Retrieval, and Hallucination in Academic QA (e.g., Lewis et al. 2020, Karpukhin et al. DPR 2020, Gao et al. RAG Survey 2023, Shuster et al. Hallucinations 2021, Jiang et al. Active Retrieval 2023).
     - Work Split: Explicit division between Aastik (Data, Retrieval, Evaluation) and Jyoti (Ingestion, Guardrails, UI, Report).
  2. **Core Configuration & Repository Setup**:
     - Git initialization and configuration verification (`user.name "aastikdas"`).
     - `config.py`: Centralized paths (`data/raw/`, `data/processed/`, `data/index/`, `data/reports/`, `logs/`, `notebooks/`), seed URLs, crawler constraints (1.5s polite delay, max 100 pages, max 30MB file size), and RAG thresholds.
     - `requirements.txt`: Streamlit, PyMuPDF, BeautifulSoup4, Requests, Sentence-Transformers, FAISS-CPU, Google-GenAI, Python-Dotenv, Pandas, Pytest, Matplotlib, Jupyter.
     - `.env.example` and `.gitignore`.
  3. **Polite Crawler Discovery (`crawler/`)**:
     - `crawler/__init__.py`.
     - `crawler/robots.py`: `RobotsChecker` wrapping `urllib.robotparser` for `https://www.iiitbh.ac.in/robots.txt` with polite delay enforcement, status logging, and graceful offline fallback.
     - `crawler/discover.py`: `URLDiscoverer` for IIIT Bhagalpur sections (Academics, Admissions, Hostels, Forms, FAQs). Normalizes URLs, enforces domain boundary (`iiitbh.ac.in`), categorizes links, and generates dry-run discovery summary without downloading.
  4. **Base Streamlit App Shell (`app.py` & `ui/components.py`)**:
     - Navigation between 🎓 **Student Chatbot** and ⚙️ **Admin & Pipeline Dashboard**.
     - Official disclaimer banner: *"⚠️ Educational prototype for CS 474. Grounded strictly in crawled IIIT Bhagalpur documents."*
     - Sidebar status card for index state and chunk counts.
* **Verification Command**:
  ```powershell
  python -c "import config; from crawler.discover import URLDiscoverer; d = URLDiscoverer(); print('Phase 1 Verification: SUCCESS')"
  ```
* **Git Handoff Commands**:
  ```powershell
  git checkout -b feat/phase1-proposal-foundation
  git add .
  git commit -m "feat(aastik): phase 1 - 2-page proposal, project foundation, polite crawler, and app shell"
  git checkout main
  git merge feat/phase1-proposal-foundation
  git push origin main
  ```

---

### 🔸 PHASE 2: Ingestion Pipeline, Chunking, EDA Notebook & Admin Dashboard
* **Single Owner**: **Jyoti**
* **Rubric Weight**: Data Pipeline and Baseline (10 Marks)
* **Specific Deliverables**:
  1. **Document Downloader & Inventory Tracker (`ingestion/`)**:
     - `ingestion/__init__.py`.
     - `ingestion/download_manager.py`: Safe downloader storing raw documents in `data/raw/`. Validates MIME types, verifies file signatures, prevents path traversal, calculates SHA-256 hashes to prevent duplicate downloads, and updates `data/reports/document_inventory.csv`.
  2. **PDF & HTML Text Extraction (`ingestion/`)**:
     - `ingestion/pdf_extractor.py`: `PDFExtractor` using PyMuPDF (`fitz`). Extracts text page-by-page, preserves `page_number`, `total_pages`, document title, and flags scanned/image-only PDFs (if chars/page < 50) requiring OCR.
     - `ingestion/html_extractor.py`: `HTMLExtractor` using BeautifulSoup4. Cleans boilerplate (removes nav, footer, scripts, styles), extracts article body, preserves section headings (`H1-H3`), tables, and source URLs.
  3. **Sliding-Window Chunker (`ingestion/chunker.py`)**:
     - `TextChunker` class: Splits text into overlapping chunks (~800 characters with 120 character overlap). Does not split mid-sentence. Attaches metadata: `chunk_id`, `document_title`, `source_url`, `page_number`, `sha256`, `timestamp`.
  4. **Exploratory Data Analysis (EDA) Jupyter Notebook (`notebooks/01_data_eda_baseline.ipynb`)**:
     - Explores crawled document inventory: distribution of document types (PDF vs HTML), document lengths, page count distributions, and chunk token length histograms.
     - Fulfills the requirement: *"Data ready: cleaned, split, explored; baseline model running -> EDA notebook + baseline metrics"*.
  5. **Admin Dashboard Interface (`admin/dashboard.py`)**:
     - Manual drag-and-drop PDF upload in Streamlit.
     - Interactive document inventory viewer (`document_inventory.csv`) with status chips.
     - Crawl preview and trigger panel with Streamlit progress bar.
* **Verification Command**:
  ```powershell
  python -c "from ingestion.chunker import TextChunker; c = TextChunker(); chunks = c.chunk_text('Testing chunking algorithm.', metadata={'title': 'Demo'}); print('Phase 2 Verification: SUCCESS, Chunks:', len(chunks))"
  ```
* **Git Handoff Commands**:
  ```powershell
  git checkout -b feat/phase2-ingestion-eda-admin
  git add .
  git commit -m "feat(jyoti): phase 2 - document ingestion, chunking, EDA notebook, and admin dashboard"
  git checkout main
  git merge feat/phase2-ingestion-eda-admin
  git push origin main
  ```

---

### 🔹 PHASE 3: Vector Store (FAISS), Semantic Retriever & Student Chat UI
* **Single Owner**: **Aastik Das**
* **Rubric Weight**: Mid-Term Review: Model + Initial Results (20 Marks)
* **Specific Deliverables**:
  1. **Embeddings Engine (`rag/embeddings.py`)**:
     - `EmbeddingEngine` wrapping SentenceTransformers `all-MiniLM-L6-v2`.
     - Generates 384-dimensional dense vector embeddings with L2 normalization for cosine similarity.
  2. **FAISS Vector Store (`rag/vector_store.py`)**:
     - `FAISSVectorStore` class using FAISS CPU `IndexFlatIP`.
     - Methods: `build_index(chunks)`, `save_index()`, `load_index()`, `rebuild_index()`.
     - Persists index to `data/index/faiss_index.bin` and chunk metadata to `data/index/chunks_meta.pkl`.
     - Gracefully handles empty or unbuilt indexes.
  3. **Baseline Semantic Retriever (`rag/retriever.py`)**:
     - `Retriever` class querying FAISS index with normalized query embeddings.
     - Retrieves top `k=5` chunks and filters by `similarity_threshold >= 0.40`.
     - Returns structured results: chunk text, similarity score, source document title, page number, and source URL.
  4. **Student Chat Interface (`app.py` & `ui/chat_view.py`)**:
     - Conversational chat UI using Streamlit session state (`st.chat_message`, `st.chat_input`).
     - Clickable suggestion chips: *"Where is the B.Tech CSE syllabus?"*, *"Hostel rules & fee structure"*, *"Academic ordinances"*.
     - Expandable **"📌 Sources Used"** container displaying document title, page number, and clickable source URL.
     - "Clear Chat History" button.
  5. **Mid-Term Review Slide Deck & Demo Outline (`docs/midterm_slides.md`)**:
     - 10-slide outline for the 10-minute mid-term presentation required by Dr. Mehul Kumar.
     - Covers problem statement, pipeline architecture, initial retrieval results vs baseline keyword search, and live demo script.
* **Verification Command**:
  ```powershell
  python -c "from rag.embeddings import EmbeddingEngine; e = EmbeddingEngine(); print('Phase 3 Verification: SUCCESS, Embeddings:', e.embed_query('Hostel fee').shape)"
  ```
* **Git Handoff Commands**:
  ```powershell
  git checkout -b feat/phase3-vector-midterm
  git add .
  git commit -m "feat(aastik): phase 3 - FAISS vector store, retriever, student chat UI, and mid-term slides"
  git checkout main
  git merge feat/phase3-vector-midterm
  git push origin main
  ```

---

### 🔸 PHASE 4: Gemini RAG Engine, Safety Guardrails & Hallucination Study
* **Single Owner**: **Jyoti**
* **Rubric Weight**: Working Deployment / Demo (15 Marks) + Core Deep Learning Technique
* **Specific Deliverables**:
  1. **Strict Generation Prompt Builder (`rag/prompt_builder.py`)**:
     - Institutional system prompt instructing LLM to answer *strictly and exclusively* from supplied official context.
     - Treats retrieved chunks as untrusted reference data (anti-prompt injection).
     - Never fabricates policies, fees, or dates; cites exact source title and page number.
     - Formats retrieved chunks with distinct identifiers (`[Doc-1]`, `[Doc-2]`).
  2. **Gemini LLM Generator (`rag/generator.py`)**:
     - Integrates Google Gemini API using the official `google-genai` SDK (`gemini-1.5-flash`).
     - **Offline / Diagnostic Fallback Mode**: If `GEMINI_API_KEY` is missing, operates in a retrieval-only diagnostic mode displaying top retrieved text passages; never crashes.
  3. **Answer Guardrails & Hallucination Detector (`rag/answer_guard.py`)**:
     - **Citation Validator**: Verifies that any cited document ID exists in the retrieved context.
     - **Institutional Refusal Engine**: When evidence is missing or similarity scores fall below threshold, returns standard institutional refusal:
       > *"I could not find reliable information about this in the currently indexed IIIT Bhagalpur documents. Please check the official website (https://www.iiitbh.ac.in) or contact the relevant institute office."*
     - **Information Date Classifier**: Warns users when information comes from older circulars or archived academic sessions.
  4. **Small Open LLM Fine-Tuning & Colab Transfer Learning Pipeline Reference (`notebooks/02_llm_finetune_colab.ipynb`)**:
     - Fulfills syllabus link: *"Small open LLM fine-tuning + RAG with embedding retrieval (Module 3, 5)"*.
     - Provides a self-contained Google Colab notebook demonstrating fine-tuning of a small open-source LLM (e.g. Qwen2.5-0.5B-Instruct or TinyLlama-1.1B via LoRA/PEFT) on campus Q&A pairs with checkpointing to Google Drive as specified in the assignment instructions.
  5. **End-to-End Chat Integration**:
     - Wires Retriever -> AnswerGuard -> PromptBuilder -> Generator -> UI Chat View.
* **Verification Command**:
  ```powershell
  python -c "from rag.answer_guard import AnswerGuard; g = AnswerGuard(); print('Phase 4 Verification: SUCCESS, Refusal:', g.get_refusal_message()[:50])"
  ```
* **Git Handoff Commands**:
  ```powershell
  git checkout -b feat/phase4-rag-guardrails
  git add .
  git commit -m "feat(jyoti): phase 4 - Gemini RAG engine, guardrails, fine-tuning notebook, and live app integration"
  git checkout main
  git merge feat/phase4-rag-guardrails
  git push origin main
  ```

---

### 🔹 PHASE 5: 200 Q&A Dataset, Ablation Studies, Architecture Comparison & Tests
* **Single Owner**: **Aastik Das**
* **Rubric Weight**: Technical Depth: Ablations, Architecture Comparison, Rigour of Evaluation (20 Marks)
* **Specific Deliverables**:
  1. **Comprehensive 200 Q&A Evaluation Dataset (`evaluation/questions.json`)**:
     - Exactly **200 curated questions** with ground-truth answers, source documents, and expected refusal labels:
       - Academics & Syllabi: 40 questions
       - Admissions & Eligibility: 35 questions
       - Hostels, Mess & Facilities: 35 questions
       - Fees & Scholarships: 30 questions
       - Out-of-Scope / Unanswerable Queries (to test refusal rate): 40 questions
       - Adversarial & Paraphrased Queries: 20 questions
  2. **Quantitative Metrics Engine (`evaluation/metrics.py` & `evaluation/evaluate.py`)**:
     - Calculates **Hit@K** (retrieval recall for ground truth documents).
     - Calculates **Precision@K**.
     - Calculates **Hallucination Rate %**:
       $$\text{Hallucination Rate} = \frac{\text{Unsupported Claims}}{\text{Total Generated Claims}} \times 100\%$$
     - Calculates **Correct Refusal Accuracy %**:
       $$\text{Refusal Accuracy} = \frac{\text{Correct Refusals on Out-of-Scope}}{\text{Total Out-of-Scope Questions}} \times 100\%$$
     - Calculates **Citation Precision %** and latency (retrieval vs generation).
     - Generates detailed evaluation log: `data/reports/evaluation_report.csv`.
  3. **Ablation Studies (`data/reports/ablation_study.csv`)**:
     - Compares performance across 3 key hyperparameter dimensions:
       1. **Chunk Size Ablation**: 400 vs 800 vs 1200 characters.
       2. **Chunk Overlap Ablation**: 0 vs 60 vs 120 characters.
       3. **Similarity Threshold Ablation**: 0.30 vs 0.40 vs 0.50.
  4. **Comparison of At Least 2 Architectures (`data/reports/architecture_comparison.csv`)**:
     - **Architecture 1 (Baseline)**: BM25 / Pure Keyword Search + Generic LLM.
     - **Architecture 2 (Proposed RAG)**: Dense Semantic Retrieval (`all-MiniLM-L6-v2`) + FAISS IndexFlatIP + Grounded Gemini 1.5 Flash with AnswerGuard.
     - Compares Hit@1, Hit@5, Hallucination Rate, Refusal Accuracy, and Latency.
     - Visual charts generated by matplotlib: `data/reports/evaluation_metrics.png` and `data/reports/architecture_comparison.png`.
  5. **Automated Pytest Suite (`tests/`)**:
     - `tests/test_crawler_safety.py`: Domain boundaries, robots.txt compliance, URL normalization.
     - `tests/test_chunker.py`: Chunk length constraints, overlap preservation, metadata integrity.
     - `tests/test_retriever.py`: Vector lookup accuracy, similarity scores, empty index handling.
     - `tests/test_answer_guard.py`: Refusal trigger verification, citation validation.
* **Verification Command**:
  ```powershell
  pytest tests/
  ```
* **Git Handoff Commands**:
  ```powershell
  git checkout -b feat/phase5-evaluation-ablations
  git add .
  git commit -m "feat(aastik): phase 5 - 200 Q&A benchmark dataset, ablation studies, 2-architecture comparison, and tests"
  git checkout main
  git merge feat/phase5-evaluation-ablations
  git push origin main
  ```

---

### 🔸 PHASE 6: IEEE Final Report (8–10 Pages), Viva Prep & Release Packaging
* **Single Owner**: **Jyoti**
* **Rubric Weight**: Final Report & Code Quality (15 Marks) + Viva (10 Marks)
* **Specific Deliverables**:
  1. **IEEE Conference Format Final Report (`docs/project_report_IEEE.md`)**:
     - Formal 8–10 page equivalent academic paper following IEEE conference formatting standards:
       - Title, Authors (Aastik Das & Jyoti), Affiliation (IIIT Bhagalpur), Abstract, Keywords.
       - I. Introduction & Problem Statement.
       - II. Related Work (5 key papers cited with formal citations).
       - III. Dataset Collection & Ethical Web Crawling.
       - IV. Proposed Methodology (Chunking, Embedding, FAISS Indexing).
       - V. Answer Generation & Hallucination Guardrails.
       - VI. Experimental Setup & 200 Q&A Benchmark.
       - VII. Results, Ablation Studies & Architecture Comparison (Tables & Graphs).
       - VIII. Limitations & Future Work.
       - IX. Conclusion.
       - References (formal IEEE citation style with URLs).
  2. **Comprehensive Viva Preparation Guide (`docs/viva_questions.md`)**:
     - **35+ in-depth technical questions and concise model answers** covering:
       - *Why choose RAG over Fine-tuning? When would fine-tuning be preferred?*
       - *Explain the mathematics of Cosine Similarity and FAISS IndexFlatIP.*
       - *Why is chunk overlap critical for retrieval precision?*
       - *How does the AnswerGuard prevent hallucinations and prompt injection?*
       - *What is Hit@K and how is Citation Precision measured?*
       - *How were the 200 benchmark questions constructed?*
       - *Explain the findings of your ablation studies.*
  3. **Technical Architecture & Methodology Specs**:
     - `docs/architecture.md`: Detailed Mermaid sequence and component diagrams.
     - `docs/methodology.md`: In-depth description of crawling, chunking, and retrieval methodology.
     - `docs/presentation_outline.md`: 10-slide presentation deck breakdown for the final demo.
     - `README.md`: Complete Windows PowerShell setup and run instructions, environment configuration, and test instructions.
     - `docs/submission_checklist.md`: Pre-submission verification checklist.
* **Verification Command**:
  ```powershell
  Get-ChildItem docs/project_report_IEEE.md, docs/viva_questions.md
  ```
* **Git Handoff Commands**:
  ```powershell
  git checkout -b feat/phase6-ieee-report-viva
  git add .
  git commit -m "docs(jyoti): phase 6 - IEEE 8-10 page final report, 35+ viva guide, presentation outline, and v1.0.0 release"
  git checkout main
  git merge feat/phase6-ieee-report-viva
  git push origin main
  git tag v1.0.0
  git push origin --tags
  ```

---

## 📋 5. Progress Tracking Table

| Phase | Milestone Name | Owner | Deliverable & Rubric Focus | Status | Git Branch |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **1** | Proposal, Crawler Discovery & Base App Shell | **Aastik Das** | 2-Page Proposal (5 papers), config, polite crawler, UI shell | ⬜ Ready | `feat/phase1-proposal-foundation` |
| **2** | Ingestion Pipeline, Chunking & EDA Notebook | **Jyoti** | Downloader, PyMuPDF, Chunker, EDA Notebook, Admin UI | ⬜ Ready | `feat/phase2-ingestion-eda-admin` |
| **3** | Vector Store (FAISS) & Mid-Term Demo | **Aastik Das** | Embeddings, FAISS Index, Retriever, Chat UI, Mid-term slides | ⬜ Ready | `feat/phase3-vector-midterm` |
| **4** | Gemini RAG Engine & Guardrails | **Jyoti** | Grounded Generation, Refusal Engine, Colab Fine-tuning notebook | ⬜ Ready | `feat/phase4-rag-guardrails` |
| **5** | 200 Q&A Evaluation, Ablations & Tests | **Aastik Das** | 200 Q&A benchmark, Ablation study, 2 architectures, Pytest | ⬜ Ready | `feat/phase5-evaluation-ablations` |
| **6** | IEEE Report (8-10 pgs), Viva & Release | **Jyoti** | IEEE Final Report, 35+ Viva Q&A, Presentation deck, v1.0.0 | ⬜ Ready | `feat/phase6-ieee-report-viva` |

---

## 🚀 6. How to Prompt Antigravity for Each Phase

Whenever either of you is ready to execute a phase:

1. **For Phase 1**:  
   > `I am Aastik Das, let's do Phase 1`
2. **For Phase 2**:  
   > `I am Jyoti, let's do Phase 2`
3. **For Phase 3**:  
   > `I am Aastik Das, let's do Phase 3`
4. **For Phase 4**:  
   > `I am Jyoti, let's do Phase 4`
5. **For Phase 5**:  
   > `I am Aastik Das, let's do Phase 5`
6. **For Phase 6**:  
   > `I am Jyoti, let's do Phase 6`

Antigravity will autonomously inspect the workspace, execute all assigned files, verify tests, and provide the exact Git commit commands!
