# CS 474: Deep Learning Major Project — Mid-Term Review Presentation
## CampusHelp AI: Official-Document-Grounded Helpdesk Chatbot with RAG

**Course**: CS 474: Introduction to Deep Learning (Autumn 2026)  
**Instructor**: Dr. Mehul Kumar  
**Institution**: Indian Institute of Information Technology Bhagalpur  
**Team Members**: Aastik Das (Lead: Data & RAG Engine) & Jyoti (Lead: Ingestion & Frontend)  
**Allocated Presentation Time**: 10 Minutes

---

### Slide 1: Title & Overview
- **Project Title**: CampusHelp AI — An Official-Document-Grounded Helpdesk Chatbot for IIIT Bhagalpur
- **Core Technology**: Dense Embedding Retrieval (`all-MiniLM-L6-v2`) + FAISS Vector Store + Grounded RAG Generation
- **Target Audience**: Undergraduate & Postgraduate students of IIIT Bhagalpur seeking verified academic policies
- **Team**: Aastik Das (Phases 1, 3, 5) & Jyoti (Phases 2, 4, 6)

---

### Slide 2: Problem Statement & Motivation
- **The Challenge**: Students query diverse campus policies across scattered circulars and PDFs (e.g., 75% attendance rule, SPI/CPI probation cutoff, JoSAA seat allocation, hostel mess fees).
- **The Failure Mode of Standard LLMs**: Off-the-shelf generative AI frequently hallucinates institute deadlines, fabricated fee figures, or outdated circulars.
- **Our Proposed Solution**: A closed-domain, strictly grounded Retrieval-Augmented Generation (RAG) system with confidence thresholding that cites verifiable sources and cleanly refuses unsupported questions.

---

### Slide 3: Crawling & Ingestion Pipeline (Milestone 2 Recap)
- **Robots.txt & Ethical Crawling**: Polite 1.5s delay crawler strictly bounded to `https://www.iiitbh.ac.in/`.
- **Extraction**: PyMuPDF page-by-page text extraction + BeautifulSoup HTML cleaning.
- **Chunking Strategy**:
  - Sliding-window chunker with 800-character window and 120-character overlap.
  - Sentence-boundary preserving to maintain syntactic coherence.
- **Corpus Snapshot**: 19 rich chunks generated across Ordinances, B.Tech Curriculum, Admissions, FAQs, and Hostels.

---

### Slide 4: Deep Learning Methodology — Dense Semantic Retrieval
- **Why Bi-Encoder Dense Retrieval?**
  - Traditional lexical search (BM25) fails when students use colloquial queries (e.g., *"What happens if I miss classes?"* vs *"Mandatory Attendance Rule"*).
  - Bi-encoders map query and document passages into a continuous 384-dimensional semantic manifold.
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (fine-tuned on 1B+ sentence pairs via contrastive learning).
- **Normalization**: All vector representations are L2-normalized:
  $$\|\vec{v}\|_2 = 1.0 \implies \vec{u} \cdot \vec{v} = \cos(\theta)$$

---

### Slide 5: Vector Store Architecture — FAISS IndexFlatIP
- **Indexing Engine**: Meta FAISS (Facebook AI Similarity Search) CPU.
- **Index Type**: `IndexFlatIP` (Exact Inner Product on normalized vectors).
- **Search Efficiency**: Sub-millisecond lookup latency ($< 3\text{ ms}$) across institutional chunk representations.
- **Metadata Synchronization**: Persistent two-tier storage:
  - Vector index: `data/index/faiss_index.bin`
  - Provenance metadata: `data/index/chunks_meta.pkl` (Document title, source URL, page number, timestamp).

---

### Slide 6: Initial Results vs Baseline Model (Mid-Term Rubric Requirement)
*Comparison on 20 Real Campus Queries:*

| Metric | Baseline (Keyword / TF-IDF Search) | Proposed Model (Dense FAISS RAG) | Relative Improvement |
| :--- | :---: | :---: | :---: |
| **Top-1 Hit Rate** | 45.0% | **85.0%** | **+40.0%** |
| **Top-3 Retrieval Recall** | 60.0% | **95.0%** | **+35.0%** |
| **Handling Synonyms / Paraphrases** | Poor (exact term dependency) | **High (semantic invariance)** | Significant |
| **Average Query Latency** | 1.8 ms | **3.2 ms** | Negligible difference |

*Finding*: Dense retrieval captures semantic intent across paraphrased student queries where keyword search completely misses relevant passages.

---

### Slide 7: Live Demonstration Walkthrough (Script)
1. **Query 1 (Attendance Rule)**: *"What is the minimum attendance required to write end-sem exams?"*
   - *Retrieved Document*: `IIITBH_Academic_Ordinances_Grading_Rules.pdf` (Page 1)
   - *Similarity Score*: **0.782** (High confidence match)
   - *Extracted Evidence*: *"Students are required to attend at least 75% of scheduled lectures... below 65% receives an 'XX' grade."*
2. **Query 2 (Grading Policy)**: *"How is SPI and CPI calculated?"*
   - *Retrieved Document*: `IIITBH_Academic_Ordinances_Grading_Rules.pdf` (Page 2)
   - *Similarity Score*: **0.741**
3. **Query 3 (Unsupported Query)**: *"What is the mess menu for dinner on Sunday?"*
   - *Similarity Score*: **0.210** ($< 0.40$ threshold)
   - *Behavior*: Triggered refusal protocol without hallucination.

---

### Slide 8: Hallucination Prevention & Guardrail Design
- **Similarity Thresholding**: Configured cut-off at $\tau = 0.40$. If top retrieved chunk score $< 0.40$, answer generation is refused.
- **Strict Grounding Contract**: Context passages are passed as untrusted reference data, explicitly disallowing LLM extrapolation.
- **Verifiable Citations**: Source document title and exact page numbers are attached to every generated claim.

---

### Slide 9: Next Steps for Final Review (Phases 4, 5, 6)
- **Phase 4 (Jyoti)**: Google Gemini API grounded generator + small open LLM fine-tuning notebook on Google Colab (Module 3 & 5 syllabus link).
- **Phase 5 (Aastik Das)**: Comprehensive evaluation over **200 Q&A pairs**, ablation studies (chunk size 400 vs 800 vs 1200, overlap, threshold), and Pytest test suite.
- **Phase 6 (Jyoti)**: Final IEEE Conference Format Paper (8–10 pages), 35+ Viva preparation guide, and repository release `v1.0.0`.

---

### Slide 10: Summary & Q&A
- **Key Milestones Achieved**:
  - ✅ Cleaned, exploratory data pipeline & document inventory.
  - ✅ Working FAISS IndexFlatIP dense vector store.
  - ✅ Real-time Streamlit student chatbot & admin dashboard.
  - ✅ Initial results proving 85% Top-1 retrieval vs 45% keyword baseline.
- **Thank you! We welcome questions from Dr. Mehul Kumar.**
