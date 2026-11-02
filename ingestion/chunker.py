"""
Sliding-Window Document Chunker.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Implements sentence-boundary-preserving sliding-window chunking (800 chars, 120 overlap).
Enriches every chunk with granular metadata for precise institutional citation.
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config



class TextChunker:
    """Splits institutional text into semantically coherent overlapping chunks with metadata."""

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")

    @staticmethod
    def split_into_sentences(text: str) -> List[str]:
        """
        Splits text into sentences using punctuation boundaries while keeping
        paragraphs, abbreviations, and list items reasonably intact.
        """
        if not text:
            return []
        # Split on double newlines (paragraphs) first or sentence end markers
        # Regex captures sentence terminators followed by whitespace or line breaks
        raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\n])|\n\n+", text)
        sentences = [s.strip() for s in raw_sentences if s.strip()]
        return sentences

    def chunk_text(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Chunks text using a sliding window that respects sentence boundaries.

        Args:
            text: The text to chunk.
            metadata: Base metadata (title, url, page_number, sha256, etc.)

        Returns:
            List of chunk dictionaries with granular metadata.
        """
        meta = metadata.copy() if metadata else {}
        doc_title = meta.get("title") or meta.get("document_title") or "IIIT Bhagalpur Document"
        source_url = meta.get("source_url") or meta.get("url") or ""
        page_num = meta.get("page_number", 1)
        doc_sha = meta.get("sha256", "00000000")[:8]
        category = meta.get("category", "General")

        if not text or not text.strip():
            return []

        sentences = self.split_into_sentences(text)
        if not sentences:
            sentences = [text.strip()]

        chunks: List[Dict[str, Any]] = []
        current_chunk_sentences: List[str] = []
        current_length = 0
        chunk_index = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            # If a single sentence is larger than chunk_size, split by sub-clauses or force-split
            if sentence_len > self.chunk_size:
                # Flush accumulated chunk first
                if current_chunk_sentences:
                    chunk_str = " ".join(current_chunk_sentences)
                    chunk_id = f"doc_{doc_sha}_p{page_num}_c{chunk_index:03d}"
                    chunks.append(self._build_chunk_record(chunk_id, chunk_str, doc_title, source_url, page_num, doc_sha, category, meta))
                    chunk_index += 1
                    current_chunk_sentences = []
                    current_length = 0

                # Break the oversized sentence into windowed parts
                sub_start = 0
                while sub_start < sentence_len:
                    sub_end = min(sub_start + self.chunk_size, sentence_len)
                    sub_text = sentence[sub_start:sub_end].strip()
                    if sub_text:
                        chunk_id = f"doc_{doc_sha}_p{page_num}_c{chunk_index:03d}"
                        chunks.append(self._build_chunk_record(chunk_id, sub_text, doc_title, source_url, page_num, doc_sha, category, meta))
                        chunk_index += 1
                    sub_start += (self.chunk_size - self.chunk_overlap)
                continue

            # Check if adding this sentence exceeds chunk_size
            if current_length + sentence_len + (1 if current_chunk_sentences else 0) > self.chunk_size:
                # Chunk completed; save it
                chunk_str = " ".join(current_chunk_sentences)
                chunk_id = f"doc_{doc_sha}_p{page_num}_c{chunk_index:03d}"
                chunks.append(self._build_chunk_record(chunk_id, chunk_str, doc_title, source_url, page_num, doc_sha, category, meta))
                chunk_index += 1

                # Sliding window overlap: keep tail sentences totaling ~chunk_overlap
                overlap_sentences: List[str] = []
                overlap_len = 0
                for prev_sent in reversed(current_chunk_sentences):
                    if overlap_len + len(prev_sent) <= self.chunk_overlap or not overlap_sentences:
                        overlap_sentences.insert(0, prev_sent)
                        overlap_len += len(prev_sent) + 1
                    else:
                        break

                current_chunk_sentences = overlap_sentences + [sentence]
                current_length = sum(len(s) for s in current_chunk_sentences) + len(current_chunk_sentences) - 1
            else:
                current_chunk_sentences.append(sentence)
                current_length += sentence_len + (1 if len(current_chunk_sentences) > 1 else 0)

        # Flush any trailing sentences
        if current_chunk_sentences:
            chunk_str = " ".join(current_chunk_sentences)
            chunk_id = f"doc_{doc_sha}_p{page_num}_c{chunk_index:03d}"
            chunks.append(self._build_chunk_record(chunk_id, chunk_str, doc_title, source_url, page_num, doc_sha, category, meta))

        return chunks

    @staticmethod
    def _build_chunk_record(
        chunk_id: str,
        text: str,
        title: str,
        url: str,
        page_num: int,
        sha: str,
        category: str,
        extra_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Constructs a standardized chunk dictionary."""
        words = text.split()
        return {
            "chunk_id": chunk_id,
            "text": text,
            "char_count": len(text),
            "word_count": len(words),
            "document_title": title,
            "source_url": url,
            "page_number": page_num,
            "total_pages": extra_meta.get("total_pages", 1),
            "sha256": extra_meta.get("sha256", sha),
            "category": category,
            "timestamp": datetime.now().isoformat(),
        }

    def chunk_document_data(self, doc_data: Dict[str, Any], base_meta: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Chunks structured output from PDFExtractor or HTMLExtractor.
        For PDFs with multiple pages, page_number is strictly preserved.
        """
        meta = base_meta.copy() if base_meta else {}
        meta["document_title"] = doc_data.get("title", meta.get("title", "IIIT Bhagalpur Document"))
        meta["total_pages"] = doc_data.get("total_pages", 1)

        all_chunks: List[Dict[str, Any]] = []

        # If pages list exists (from PDFExtractor)
        if "pages" in doc_data and doc_data["pages"]:
            for page in doc_data["pages"]:
                page_meta = meta.copy()
                page_meta["page_number"] = page["page_number"]
                if page["text"] and not page.get("is_scanned", False):
                    chunks = self.chunk_text(page["text"], metadata=page_meta)
                    all_chunks.extend(chunks)
        # If HTML sections exist (from HTMLExtractor)
        elif "sections" in doc_data and doc_data["sections"]:
            meta["page_number"] = 1
            for section in doc_data["sections"]:
                heading = section.get("heading", "")
                content = section.get("content", "")
                if content:
                    sec_text = f"## {heading}\n{content}" if heading else content
                    chunks = self.chunk_text(sec_text, metadata=meta)
                    all_chunks.extend(chunks)
        # Fallback to full_text or clean_text
        else:
            raw_text = doc_data.get("full_text") or doc_data.get("clean_text") or ""
            chunks = self.chunk_text(raw_text, metadata=meta)
            all_chunks.extend(chunks)

        return all_chunks

    @staticmethod
    def save_chunks(chunks: List[Dict[str, Any]], output_file: Optional[Path] = None) -> Path:
        """Saves chunks as a structured JSON file in data/processed/chunks.json."""
        out_path = Path(output_file) if output_file else config.DATA_PROCESSED_DIR / "chunks.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        return out_path

    @staticmethod
    def load_chunks(input_file: Optional[Path] = None) -> List[Dict[str, Any]]:
        """Loads chunks from data/processed/chunks.json."""
        in_path = Path(input_file) if input_file else config.DATA_PROCESSED_DIR / "chunks.json"
        if not in_path.exists():
            return []
        with open(in_path, "r", encoding="utf-8") as f:
            return json.load(f)
