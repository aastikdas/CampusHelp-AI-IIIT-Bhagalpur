"""
Configuration module for CampusHelp AI (IIIT Bhagalpur Helpdesk RAG Chatbot).
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar, Autumn 2026.
Centralizes all directories, crawling constraints, RAG thresholds, and model parameters.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass



# Base Project Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_INDEX_DIR = DATA_DIR / "index"
DATA_REPORTS_DIR = DATA_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
DOCS_DIR = BASE_DIR / "docs"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Ensure all runtime directories exist
for path in [DATA_DIR, DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_INDEX_DIR, DATA_REPORTS_DIR, LOGS_DIR, DOCS_DIR, NOTEBOOKS_DIR]:
    path.mkdir(parents=True, exist_ok=True)


class Config:
    """Application & Pipeline Configuration."""

    # Project Directories
    BASE_DIR = BASE_DIR
    DATA_DIR = DATA_DIR
    DATA_RAW_DIR = DATA_RAW_DIR
    DATA_PROCESSED_DIR = DATA_PROCESSED_DIR
    DATA_INDEX_DIR = DATA_INDEX_DIR
    DATA_REPORTS_DIR = DATA_REPORTS_DIR
    LOGS_DIR = LOGS_DIR
    DOCS_DIR = DOCS_DIR
    NOTEBOOKS_DIR = NOTEBOOKS_DIR

    # Project Branding & Course Metadata
    COURSE_CODE = "CS 474"
    COURSE_NAME = "Introduction to Deep Learning"
    INSTRUCTOR = "Dr. Mehul Kumar"
    SEMESTER = "Autumn 2026"
    INSTITUTE_NAME = "Indian Institute of Information Technology Bhagalpur"
    INSTITUTE_SHORT_NAME = "IIIT Bhagalpur"
    APP_TITLE = "CampusHelp AI — IIIT Bhagalpur Helpdesk"
    PROJECT_VERSION = "1.0.0"

    # Team Attribution
    TEAM_MEMBERS = ["Aastik Das", "Jyoti"]

    # Official Institute Web Endpoints
    BASE_URL = "https://www.iiitbh.ac.in"
    ALLOWED_DOMAINS = ["iiitbh.ac.in", "www.iiitbh.ac.in"]
    SEED_URLS = [
        "https://www.iiitbh.ac.in/",
        "https://iiitbh.ac.in/course-curriculum",
        "https://iiitbh.ac.in/hostels",
        "https://www.iiitbh.ac.in/student-affairs",
        "https://www.iiitbh.ac.in/faqs",
        "https://iiitbh.ac.in/btech-admission",
        "https://iiitbh.ac.in/index.php/downloads",
        "https://www.iiitbh.ac.in/course-registration",
    ]

    # Polite Crawling Settings
    USER_AGENT = "CampusHelpAI-AcademicBot/1.0 (+http://iiitbh.ac.in; CS474 academic research prototype)"
    CRAWL_DELAY_SECONDS = 1.5
    MAX_CRAWL_DEPTH = 3
    MAX_CRAWL_PAGES = 100
    MAX_FILE_SIZE_BYTES = 30 * 1024 * 1024  # 30 MB
    REQUEST_TIMEOUT_SECONDS = 12

    # RAG Ingestion & Chunking Settings
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 120

    # Vector Store & Embedding Settings
    EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
    FAISS_INDEX_PATH = DATA_INDEX_DIR / "faiss_index.bin"
    CHUNKS_META_PATH = DATA_INDEX_DIR / "chunks_meta.pkl"
    TOP_K_RETRIEVAL = 5
    SIMILARITY_THRESHOLD = 0.40  # Cosine similarity cut-off

    # Gemini Generation Settings
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    # Inventory & Reports
    INVENTORY_CSV_PATH = DATA_REPORTS_DIR / "document_inventory.csv"
    EVALUATION_REPORT_PATH = DATA_REPORTS_DIR / "evaluation_report.csv"
    EVALUATION_CHART_PATH = DATA_REPORTS_DIR / "evaluation_metrics.png"
    ABLATION_REPORT_PATH = DATA_REPORTS_DIR / "ablation_study.csv"
    ARCHITECTURE_COMPARISON_PATH = DATA_REPORTS_DIR / "architecture_comparison.csv"

    # Security
    ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")


# Export singleton instance
config = Config()
