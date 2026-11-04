"""
PDF Text Extractor Module using PyMuPDF (fitz).
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Extracts clean text page-by-page, retains page indices for citation precision,
and flags scanned or image-only pages (<50 chars/page) requiring OCR fallback.
"""

import os
import re
from pathlib import Path
from typing import Dict, Any, List, Union, Optional
import warnings

# Import pymupdf cleanly
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None


class PDFExtractor:
    """Extracts text page-by-page from PDF files using PyMuPDF with scanned page detection."""

    MIN_CHARS_PER_PAGE_THRESHOLD = 50

    def __init__(self, min_chars_threshold: int = MIN_CHARS_PER_PAGE_THRESHOLD):
        self.min_chars_threshold = min_chars_threshold

    @staticmethod
    def clean_text(text: str) -> str:
        """Cleans extracted raw PDF text: normalizes whitespace, fixes hyphenated line breaks."""
        if not text:
            return ""
        # Fix line breaks within words (e.g., "regula-\ntions" -> "regulations")
        text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)
        # Normalize multiple spaces and non-breaking spaces
        text = text.replace("\xa0", " ").replace("\r", "")
        # Remove repeated empty newlines (more than 2 consecutive newlines)
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Strip trailing and leading whitespace
        return text.strip()

    def extract(self, file_path_or_bytes: Union[str, Path, bytes], doc_title: Optional[str] = None) -> Dict[str, Any]:
        """
        Extracts structured text page-by-page from a PDF file or binary stream.

        Returns:
            dict containing:
                - title: Document title
                - total_pages: Total number of pages
                - pages: List of dicts per page ({page_number, text, char_count, is_scanned})
                - full_text: Aggregated document text
                - is_mostly_scanned: True if >= 50% of pages are flagged as scanned/image-only
                - metadata: PDF document metadata
        """
        if fitz is None:
            raise ImportError("PyMuPDF is required to extract PDF files. Install via `pip install pymupdf`.")
        doc = None
        try:
            if isinstance(file_path_or_bytes, bytes):
                doc = fitz.open(stream=file_path_or_bytes, filetype="pdf")
                default_title = doc_title or "Uploaded PDF Document"
            else:
                path = Path(file_path_or_bytes)
                if not path.exists():
                    raise FileNotFoundError(f"PDF file not found: {path}")
                doc = fitz.open(path)
                default_title = doc_title or path.stem.replace("_", " ").title()

            if doc.is_encrypted:
                raise ValueError("PDF is encrypted and password-protected. Decrypt before ingestion.")

            total_pages = len(doc)
            pages_data: List[Dict[str, Any]] = []
            scanned_pages_count = 0
            all_text_blocks: List[str] = []

            # Extract document metadata
            meta = doc.metadata or {}
            extracted_title = meta.get("title") or default_title
            # Filter out non-descriptive generic titles
            if not extracted_title or len(extracted_title.strip()) < 3 or extracted_title.lower() in {"untitled", "microsoft word"}:
                extracted_title = default_title

            for page_idx in range(total_pages):
                page = doc.load_page(page_idx)
                raw_text = page.get_text("text") or ""
                cleaned = self.clean_text(raw_text)
                char_count = len(cleaned)

                is_scanned = char_count < self.min_chars_threshold
                if is_scanned:
                    scanned_pages_count += 1

                page_info = {
                    "page_number": page_idx + 1,
                    "text": cleaned,
                    "char_count": char_count,
                    "is_scanned": is_scanned,
                }
                pages_data.append(page_info)
                if cleaned:
                    all_text_blocks.append(f"--- Page {page_idx + 1} ---\n{cleaned}")

            is_mostly_scanned = (scanned_pages_count / total_pages >= 0.5) if total_pages > 0 else False

            return {
                "title": extracted_title,
                "total_pages": total_pages,
                "pages": pages_data,
                "full_text": "\n\n".join(all_text_blocks),
                "is_mostly_scanned": is_mostly_scanned,
                "scanned_pages_count": scanned_pages_count,
                "metadata": {
                    "author": meta.get("author", ""),
                    "creator": meta.get("creator", ""),
                    "producer": meta.get("producer", ""),
                    "creationDate": meta.get("creationDate", ""),
                    "modDate": meta.get("modDate", ""),
                },
            }

        except Exception as e:
            raise RuntimeError(f"Failed to extract text from PDF: {str(e)}") from e
        finally:
            if doc:
                doc.close()
