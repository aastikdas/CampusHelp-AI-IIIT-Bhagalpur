"""
Download Manager and Document Inventory Tracker.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Responsible for safe document acquisition, MIME validation, SHA-256 deduplication,
and centralized inventory logging in data/reports/document_inventory.csv.
"""

import os
import re
import sys
import hashlib
import mimetypes
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import requests
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config



class DownloadManager:
    """Manages secure document downloads, file validations, and inventory tracking."""

    # Allowed extensions and magic signatures
    ALLOWED_EXTENSIONS = {".pdf", ".html", ".htm", ".txt", ".json"}
    PDF_MAGIC_BYTES = b"%PDF"
    HTML_PATTERNS = [b"<!doctype html", b"<html", b"<head", b"<body", b"<div", b"<p"]

    INVENTORY_COLUMNS = [
        "doc_id",
        "title",
        "source_url",
        "filename",
        "file_type",
        "file_size_bytes",
        "sha256",
        "page_count",
        "category",
        "ingestion_timestamp",
        "status",
    ]

    def __init__(self, raw_dir: Optional[Path] = None, inventory_path: Optional[Path] = None):
        self.raw_dir = Path(raw_dir) if raw_dir else config.DATA_RAW_DIR
        self.inventory_path = Path(inventory_path) if inventory_path else config.INVENTORY_CSV_PATH
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.inventory_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_inventory()

    def _init_inventory(self) -> None:
        """Initializes the document inventory CSV if not already present."""
        if not self.inventory_path.exists() or self.inventory_path.stat().st_size == 0:
            df = pd.DataFrame(columns=self.INVENTORY_COLUMNS)
            df.to_csv(self.inventory_path, index=False)

    @staticmethod
    def compute_sha256(data_or_path: Any) -> str:
        """Calculates SHA-256 cryptographic hash of bytes or a file path."""
        hasher = hashlib.sha256()
        if isinstance(data_or_path, (str, Path)):
            with open(data_or_path, "rb") as f:
                while chunk := f.read(65536):
                    hasher.update(chunk)
        elif isinstance(data_or_path, bytes):
            hasher.update(data_or_path)
        elif hasattr(data_or_path, "read"):
            data_or_path.seek(0)
            while chunk := data_or_path.read(65536):
                hasher.update(chunk)
            data_or_path.seek(0)
        else:
            raise TypeError("Unsupported type for SHA-256 calculation")
        return hasher.hexdigest()

    def is_duplicate(self, sha256_hash: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Checks if a document with this SHA-256 hash already exists in inventory."""
        df = self.get_inventory()
        if df.empty or "sha256" not in df.columns:
            return False, None
        
        matches = df[df["sha256"] == sha256_hash]
        if not matches.empty:
            return True, matches.iloc[0].to_dict()
        return False, None

    def validate_file(self, content: bytes, filename: str) -> Tuple[bool, str]:
        """
        Validates file safety:
        - Prevents directory traversal attacks
        - Verifies size limits (< 30 MB)
        - Checks magic byte signatures for PDF and HTML
        """
        # Directory traversal prevention
        clean_name = Path(filename).name
        if clean_name != filename or ".." in filename or filename.startswith(("/", "\\")):
            return False, "Security Alert: Path traversal attempt detected."

        # Size check
        if len(content) > config.MAX_FILE_SIZE_BYTES:
            return False, f"File exceeds maximum allowed size ({config.MAX_FILE_SIZE_BYTES / (1024*1024):.1f} MB)."

        ext = Path(clean_name).suffix.lower()
        if ext not in self.ALLOWED_EXTENSIONS:
            return False, f"File extension '{ext}' is not permitted. Allowed: {self.ALLOWED_EXTENSIONS}"

        # Signature validation
        if ext == ".pdf":
            if not content.startswith(self.PDF_MAGIC_BYTES):
                return False, "File signature mismatch: File claims to be PDF but missing '%PDF' header."
        elif ext in {".html", ".htm"}:
            header = content[:500].lower()
            if not any(pattern in header for pattern in self.HTML_PATTERNS):
                return False, "File signature mismatch: Content does not appear to be valid HTML."

        return True, "Valid"

    def get_inventory(self) -> pd.DataFrame:
        """Loads the current document inventory as a pandas DataFrame."""
        if not self.inventory_path.exists() or self.inventory_path.stat().st_size == 0:
            return pd.DataFrame(columns=self.INVENTORY_COLUMNS)
        try:
            return pd.read_csv(self.inventory_path)
        except Exception:
            return pd.DataFrame(columns=self.INVENTORY_COLUMNS)

    def update_inventory(self, record: Dict[str, Any]) -> None:
        """Appends or updates a document record in document_inventory.csv."""
        df = self.get_inventory()
        # Verify required keys
        full_record = {col: record.get(col, "") for col in self.INVENTORY_COLUMNS}
        
        # Check if record already exists by doc_id or sha256
        if not df.empty and "sha256" in df.columns and full_record["sha256"]:
            idx = df.index[df["sha256"] == full_record["sha256"]].tolist()
            if idx:
                for k, v in full_record.items():
                    df.at[idx[0], k] = v
                df.to_csv(self.inventory_path, index=False)
                return

        new_row = pd.DataFrame([full_record])
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(self.inventory_path, index=False)

    def save_bytes(
        self,
        content: bytes,
        filename: str,
        title: str,
        source_url: str = "",
        category: str = "General",
        page_count: int = 1,
    ) -> Dict[str, Any]:
        """
        Safely saves binary content into data/raw/ and records it in the inventory.
        """
        clean_name = re.sub(r"[^\w\-_.]", "_", Path(filename).name)
        valid, msg = self.validate_file(content, clean_name)
        if not valid:
            raise ValueError(f"File validation failed: {msg}")

        sha256_hash = self.compute_sha256(content)
        is_dup, existing_rec = self.is_duplicate(sha256_hash)
        if is_dup and existing_rec:
            existing_rec["status"] = "Already Ingested (Duplicate SHA-256)"
            return existing_rec

        # Determine target file path
        target_path = self.raw_dir / clean_name
        # If file exists with same name but different content, prepend hash
        if target_path.exists():
            target_path = self.raw_dir / f"{sha256_hash[:8]}_{clean_name}"

        with open(target_path, "wb") as f:
            f.write(content)

        ext = target_path.suffix.lower()
        file_type = "PDF" if ext == ".pdf" else "HTML" if ext in {".html", ".htm"} else ext.upper().lstrip(".")
        doc_id = f"doc_{sha256_hash[:10]}"

        record = {
            "doc_id": doc_id,
            "title": title or target_path.stem.replace("_", " ").title(),
            "source_url": source_url or f"local://{target_path.name}",
            "filename": target_path.name,
            "file_type": file_type,
            "file_size_bytes": len(content),
            "sha256": sha256_hash,
            "page_count": page_count,
            "category": category,
            "ingestion_timestamp": datetime.now().isoformat(),
            "status": "Ingested",
        }

        self.update_inventory(record)
        return record

    def save_uploaded_file(
        self,
        uploaded_file: Any,
        title: Optional[str] = None,
        category: str = "Manual Upload",
    ) -> Dict[str, Any]:
        """Processes and stores a file uploaded via Streamlit st.file_uploader."""
        content = uploaded_file.read()
        filename = getattr(uploaded_file, "name", "uploaded_doc.pdf")
        doc_title = title or Path(filename).stem.replace("_", " ").title()
        return self.save_bytes(
            content=content,
            filename=filename,
            title=doc_title,
            source_url="user_upload",
            category=category,
        )

    def download_url(
        self,
        url: str,
        title: Optional[str] = None,
        category: str = "Web Crawl",
    ) -> Dict[str, Any]:
        """
        Downloads a document or web page from a URL safely adhering to crawler constraints.
        """
        headers = {"User-Agent": config.USER_AGENT}
        response = requests.get(
            url,
            headers=headers,
            timeout=config.REQUEST_TIMEOUT_SECONDS,
            stream=True,
        )
        response.raise_for_status()

        content = response.content
        # Guess extension from Content-Type header or URL
        content_type = response.headers.get("Content-Type", "")
        guessed_ext = mimetypes.guess_extension(content_type.split(";")[0].strip()) or ""
        
        url_path = Path(url.split("?")[0])
        filename = url_path.name or "index.html"
        if not Path(filename).suffix:
            filename = f"{filename}{guessed_ext or '.html'}"

        doc_title = title or filename.replace("_", " ").replace("-", " ").title()
        return self.save_bytes(
            content=content,
            filename=filename,
            title=doc_title,
            source_url=url,
            category=category,
        )
