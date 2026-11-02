# CS 474: Major Project Proposal (Autumn 2026)
## CampusHelp AI: An Official-Document-Grounded Helpdesk Chatbot with Retrieval-Augmented Generation (RAG)

**Course**: CS 474: Introduction to Deep Learning  
**Instructor**: Dr. Mehul Kumar  
**Institution**: Indian Institute of Information Technology Bhagalpur (IIIT Bhagalpur)  
**Team Members**:  
1. **Aastik Das** (Roll No: Academic Placeholder, Lead: Data Architecture & Evaluation)  
2. **Jyoti** (Roll No: Academic Placeholder, Lead: Frontend & Guardrails)  

---

### 1. Problem Statement & Motivation
University campuses manage high volumes of inquiries from prospective and enrolled students regarding curriculum, ordinances, hostel regulations, examination forms, and fee payment schedules. Current institute web portals are content-rich but distributed across hundreds of static HTML pages and circular PDFs, leading to search friction. While general-purpose Large Language Models (LLMs) can answer queries fluidly, they frequently suffer from **hallucinations**, generating fabricated deadlines, fees, or policy rules when asked institutional questions.

**CampusHelp AI** addresses this critical failure mode by implementing an end-to-end **Retrieval-Augmented Generation (RAG)** pipeline grounded exclusively in verified, publicly accessible IIIT Bhagalpur documentation (`https://www.iiitbh.ac.in/`). The system retrieves relevant official passages, extracts context, and forces the generator to cite source document titles and page numbers while strictly executing a refusal protocol whenever evidence is absent or outdated.

---

### 2. Dataset Verification & Ethical Collection
The dataset comprises official, public institute documents collected via a polite, bounded crawler respecting `robots.txt`:
1. **Academic Curricula & Syllabi**: B.Tech CSE, ECE, ME, and Mathematics & Computing curriculum sheets (`/course-curriculum`).
2. **Hostel & Student Affairs**: Hostel rules, mess guidelines, and student affairs policies (`/hostels`, `/student-affairs`).
3. **Institute Ordinances & Regulations**: Senate-approved ordinances, grading rules, attendance mandates, and branch change policies.
4. **Admissions & Fee Structures**: JoSAA/CSAB seat matrices, eligibility requirements, and tuition fee schedules (`/btech-admission`).
5. **Downloads & Official Forms**: Registration forms, medical leave applications, and bonafide request formats (`/index.php/downloads`).

**Verification Status**: All target seed URLs have been verified as public and downloadable without bypassing authentication, paywalls, or rate restrictions. Duplicate downloads are filtered using SHA-256 content hashes.

---

### 3. Related Work & Theoretical Foundation (5 Key Papers)
1. **Lewis et al. (2020) — "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (NeurIPS 2020)**:
   Introduced the formal RAG architecture combining parametric memory (pre-trained seq2seq models) with non-parametric memory (dense vector index). Our project adopts this foundation for institutional question answering.
2. **Karpukhin et al. (2020) — "Dense Passage Retrieval for Open-Domain Question Answering" (EMNLP 2020)**:
   Demonstrated that bi-encoder representations outmatch classical sparse term matching (BM25) by mapping semantic intent to continuous vector embeddings, inspiring our use of SentenceTransformers (`all-MiniLM-L6-v2`).
3. **Gao et al. (2023) — "Retrieval-Augmented Generation for Large Language Models: A Survey" (arXiv:2312.10997)**:
   Formalizes modern RAG paradigms (Naive, Advanced, and Modular RAG). We incorporate Advanced RAG mechanisms: pre-retrieval sliding-window chunking and post-retrieval citation verification.
4. **Shuster et al. (2021) — "Retrieval Augmentation Reduces Hallucination in Conversation" (EMNLP Findings 2021)**:
   Quantifies the empirical reduction of factual errors when dialogue agents are constrained by retrieved knowledge, motivating our strict refusal and hallucination evaluation protocols.
5. **Jiang et al. (2023) — "Active Retrieval Augmented Generation" (EMNLP 2023)**:
   Investigates decision boundaries for determining when an LLM should trigger retrieval versus refusing out-of-scope queries, providing the theoretical basis for our similarity threshold cut-off.

---

### 4. Proposed Technical Architecture & Methodology
- **Crawling & Ingestion**: Polite, robots.txt-compliant crawler (`crawler/discover.py`) extracting public pages and PDFs into structured text with page-level provenance.
- **Chunking & Vector Indexing**: Sliding-window chunker (800 characters, 120 character overlap) paired with SentenceTransformers embeddings and local FAISS `IndexFlatIP` (cosine similarity).
- **Generation & Guardrails**: Google Gemini API generation governed by strict institutional prompts forbidding external extrapolation, paired with an `AnswerGuard` verifying source citation presence and triggering official refusals for unsupported prompts.
- **Evaluation Benchmark**: A curated set of **200 golden Q&A pairs** evaluating Hit@K, Refusal Accuracy, and Hallucination Rate across 2 distinct architectures and ablation studies.

---

### 5. Work Split & Semester Milestones

| Milestone | Target Deliverable | Primary Lead |
| :--- | :--- | :--- |
| **Phase 1: Proposal & Scaffolding** | 2-Page Proposal, Base Config, Polite Crawler Discovery, App Shell | **Aastik Das** |
| **Phase 2: Ingestion & EDA** | PDF/HTML Extractors, Chunker, Admin Dashboard, EDA Notebook | **Jyoti** |
| **Phase 3: Vector Index & Mid-Term** | FAISS Index, Semantic Retriever, Student Chat UI, 10-Min Slide Deck | **Aastik Das** |
| **Phase 4: RAG Engine & Guardrails** | Gemini Generator, Citation Guardrails, Colab Fine-Tuning Notebook | **Jyoti** |
| **Phase 5: Evaluation & Ablations** | 200 Q&A Benchmark, Ablation Studies, Architecture Comparison, Tests | **Aastik Das** |
| **Phase 6: Final Report & Release** | IEEE 8-10 Page Final Report, 35+ Viva Guide, Submission Package | **Jyoti** |

