"""
CampusHelp AI — Document Ingestion and Preprocessing Pipeline.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Phase 2 Deliverable: Safe Document Ingestion, PDF/HTML Extractors, and Sliding-Window Chunker.
"""

from ingestion.download_manager import DownloadManager
from ingestion.pdf_extractor import PDFExtractor
from ingestion.html_extractor import HTMLExtractor
from ingestion.chunker import TextChunker

__all__ = [
    "DownloadManager",
    "PDFExtractor",
    "HTMLExtractor",
    "TextChunker",
]
