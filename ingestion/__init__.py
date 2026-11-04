"""
CampusHelp AI — Document Ingestion and Preprocessing Pipeline.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Phase 2 Deliverable: Safe Document Ingestion, PDF/HTML Extractors, and Sliding-Window Chunker.
"""

try:
    from ingestion.download_manager import DownloadManager
except Exception:
    DownloadManager = None

try:
    from ingestion.pdf_extractor import PDFExtractor
except Exception:
    PDFExtractor = None

try:
    from ingestion.html_extractor import HTMLExtractor
except Exception:
    HTMLExtractor = None

try:
    from ingestion.chunker import TextChunker
except Exception:
    TextChunker = None

__all__ = [
    "DownloadManager",
    "PDFExtractor",
    "HTMLExtractor",
    "TextChunker",
]
