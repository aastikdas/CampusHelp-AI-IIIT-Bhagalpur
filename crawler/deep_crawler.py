"""
Deep Recursive Web Crawler and Text Ingestor for IIIT Bhagalpur Portal.
Crawls https://www.iiitbh.ac.in/ up to configurable depth (from 1 up to 9 levels of redirects & links),
downloads official PDFs, extracts clean body text from HTML, and saves structured text to data/raw/.
"""

import argparse
from datetime import datetime
import logging
import os
from pathlib import Path
import re
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Set
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup
from config import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class DeepWebsiteCrawler:
    """
    Recursively crawls IIIT Bhagalpur web portal up to N levels of depth (3 to 9).
    Saves clean structured text files directly in data/raw/ and downloads important PDFs.
    """

    DEFAULT_SEEDS = [
        "https://www.iiitbh.ac.in/",
        "https://www.iiitbh.ac.in/about-iiitbh",
        "https://www.iiitbh.ac.in/administration",
        "https://www.iiitbh.ac.in/course-curriculum",
        "https://www.iiitbh.ac.in/btech-admission",
        "https://www.iiitbh.ac.in/fees-structure",
        "https://www.iiitbh.ac.in/hostels",
        "https://www.iiitbh.ac.in/student-affairs",
        "https://www.iiitbh.ac.in/faqs",
        "https://www.iiitbh.ac.in/index.php/downloads",
        "https://www.iiitbh.ac.in/academic-form",
        "https://www.iiitbh.ac.in/computer-science-engineering",
        "https://www.iiitbh.ac.in/electronics-communication-engineering",
        "https://www.iiitbh.ac.in/mechatronics-engineering",
        "https://www.iiitbh.ac.in/basic-sciences-humanities",
        "https://www.iiitbh.ac.in/training-and-placement",
        "https://www.iiitbh.ac.in/contact-us",
        "https://www.iiitbh.ac.in/anti-ragging",
        "https://www.iiitbh.ac.in/academic-calendar",
    ]

    def __init__(
        self,
        base_url: str = "https://www.iiitbh.ac.in/",
        max_depth: int = 4,
        max_pages: int = 40,
        delay_seconds: float = 0.8,
        output_dir: Optional[Path] = None,
    ):
        self.base_url = base_url
        self.max_depth = max(1, min(max_depth, 9))  # Guarded between 1 and 9
        self.max_pages = max_pages
        self.delay_seconds = delay_seconds
        self.output_dir = output_dir or config.DATA_RAW_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.visited_urls: Set[str] = set()
        self.crawled_pages: List[Dict[str, Any]] = []
        self.downloaded_pdfs: List[str] = []

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
        })

    @staticmethod
    def is_allowed_domain(url: str) -> bool:
        """Verifies if the URL belongs to IIIT Bhagalpur domain."""
        try:
            parsed = urlparse(url)
            netloc = parsed.netloc.lower()
            return "iiitbh.ac.in" in netloc
        except Exception:
            return False

    @staticmethod
    def clean_url(url: str, base_url: str = "https://www.iiitbh.ac.in/") -> Optional[str]:
        """Normalizes and cleans URL, resolving relative paths and removing tracking fragments."""
        if not url:
            return None
        url = url.strip()
        full_url = urljoin(base_url, url)
        parsed = urlparse(full_url)

        if parsed.scheme not in ("http", "https"):
            return None

        # Ignore mailto, javascript, tel, and fragment links
        if any(bad in full_url.lower() for bad in ["javascript:", "mailto:", "tel:"]):
            return None

        full_url = full_url.split("#")[0]
        parsed = urlparse(full_url)

        clean = urlunparse((parsed.scheme, parsed.netloc.lower(), parsed.path, "", parsed.query, ""))
        if clean.endswith("/") and len(parsed.path) > 1:
            clean = clean.rstrip("/")
        return clean

    @staticmethod
    def slugify(text: str) -> str:
        """Converts URL or title into a safe filename."""
        clean = re.sub(r"[^\w\s-]", "", text).strip().lower()
        return re.sub(r"[-\s]+", "_", clean)[:60]

    @staticmethod
    def detect_category(url: str, title: str) -> str:
        """Assigns an institutional category based on URL and page title."""
        combined = f"{url.lower()} {title.lower()}"
        if any(w in combined for w in ["admission", "josaa", "csab", "seat", "fee"]):
            return "Admissions & Fees"
        if any(w in combined for w in ["hostel", "mess", "warden", "curfew", "student-affair"]):
            return "Hostel & Facilities"
        if any(w in combined for w in ["curriculum", "syllabus", "course", "cse", "ece", "mea", "mac"]):
            return "Academics & Curriculum"
        if any(w in combined for w in ["ordinance", "grading", "cpi", "attendance", "rule"]):
            return "Ordinances & Regulations"
        if any(w in combined for w in ["holiday", "calendar", "notice", "tender", "circular"]):
            return "Notices & Calendars"
        if any(w in combined for w in ["placement", "recruiter", "internship", "tpo"]):
            return "Placements & Internships"
        if any(w in combined for w in ["faculty", "administration", "director", "registrar", "dean"]):
            return "Administration & Faculty"
        return "General Institute Information"

    def extract_clean_text_from_html(self, html_content: str, source_url: str) -> Dict[str, Any]:
        """Strips navigation/boilerplate and extracts clean readable content and links."""
        soup = BeautifulSoup(html_content, "html.parser")

        # 1. Remove non-content elements
        for elem in soup(["script", "style", "nav", "footer", "header", "noscript", "aside", "svg"]):
            elem.decompose()

        # 2. Extract Title
        title = "Official IIIT Bhagalpur Page"
        if soup.title and soup.title.string:
            title = soup.title.string.strip()
        elif soup.h1:
            title = soup.h1.get_text(strip=True)

        # Clean title
        title = re.sub(r"\s*\|\s*IIIT Bhagalpur.*", "", title, flags=re.IGNORECASE).strip()
        category = self.detect_category(source_url, title)

        # 3. Extract text structured by headings and paragraphs
        lines = []
        lines.append(f"TITLE: {title}")
        lines.append(f"SOURCE_URL: {source_url}")
        lines.append(f"CATEGORY: {category}")
        lines.append(f"CRAWLED_AT: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

        for tag in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "table"]):
            if tag.name in ["h1", "h2", "h3", "h4"]:
                heading_text = tag.get_text(strip=True)
                if heading_text and len(heading_text) > 3:
                    lines.append(f"\n### {heading_text}\n")
            elif tag.name == "p":
                para_text = tag.get_text(strip=True)
                if para_text and len(para_text) > 15:
                    lines.append(para_text)
            elif tag.name == "li":
                li_text = tag.get_text(strip=True)
                if li_text and len(li_text) > 5:
                    lines.append(f"- {li_text}")
            elif tag.name == "table":
                rows = []
                for tr in tag.find_all("tr"):
                    cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                    if any(cells):
                        rows.append(" | ".join(cells))
                if rows:
                    lines.append("\n" + "\n".join(rows) + "\n")

        clean_text = "\n".join(lines)

        # 4. Extract all valid internal links & PDFs
        discovered_links = set()
        for a_tag in soup.find_all("a", href=True):
            resolved = self.clean_url(a_tag["href"], base_url=source_url)
            if resolved and self.is_allowed_domain(resolved):
                discovered_links.add(resolved)

        return {
            "title": title,
            "category": category,
            "text": clean_text,
            "links": list(discovered_links),
        }

    def crawl(
        self,
        start_urls: Optional[List[str]] = None,
        max_pages: Optional[int] = None,
        max_depth: Optional[int] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Executes recursive crawling across IIIT Bhagalpur endpoints.
        Saves clean text files directly in data/raw/ and downloads important PDFs.
        """
        max_pages = max_pages or self.max_pages
        max_depth = max_depth if max_depth is not None else self.max_depth
        max_depth = max(1, min(max_depth, 9))

        seeds = start_urls or self.DEFAULT_SEEDS

        queue = deque([(self.clean_url(u), 0) for u in seeds if self.clean_url(u)])
        for u, _ in queue:
            self.visited_urls.add(u)

        logger.info(
            "Starting deep crawl with %d seeds (Limit: %d pages, Max Depth: %d)...",
            len(queue),
            max_pages,
            max_depth,
        )

        pages_crawled = 0
        saved_files = []

        while queue and pages_crawled < max_pages:
            current_url, depth = queue.popleft()

            msg = f"[{pages_crawled + 1}/{max_pages}] (Depth {depth}): {current_url}"
            logger.info(msg)
            if progress_callback:
                progress_callback(pages_crawled + 1, max_pages, current_url)

            try:
                time.sleep(self.delay_seconds)
                resp = self.session.get(current_url, timeout=12, allow_redirects=True)

                final_url = resp.url
                content_type = resp.headers.get("Content-Type", "").lower()

                # 1. Handle PDF files
                if "application/pdf" in content_type or current_url.lower().endswith(".pdf"):
                    filename = Path(unquote(urlparse(final_url).path)).name
                    if not filename.endswith(".pdf"):
                        filename = f"doc_{self.slugify(current_url)}.pdf"

                    pdf_path = self.output_dir / filename
                    with open(pdf_path, "wb") as pf:
                        pf.write(resp.content)

                    logger.info("  -> Saved official PDF: %s (%d KB)", filename, len(resp.content) // 1024)
                    saved_files.append({"type": "PDF", "file": str(pdf_path), "url": final_url})
                    self.downloaded_pdfs.append(str(pdf_path))
                    pages_crawled += 1
                    continue

                # 2. Handle HTML pages
                if "text/html" in content_type or "text/plain" in content_type:
                    extracted = self.extract_clean_text_from_html(resp.text, final_url)
                    text_content = extracted["text"]

                    # Only save if page has meaningful content
                    if len(text_content) > 120:
                        slug = self.slugify(extracted["title"] or Path(urlparse(final_url).path).name or "page")
                        txt_filename = f"web_{slug}_{pages_crawled + 1}.txt"
                        txt_path = self.output_dir / txt_filename

                        with open(txt_path, "w", encoding="utf-8") as tf:
                            tf.write(text_content)

                        logger.info("  -> Saved clean web text: %s (%d chars)", txt_filename, len(text_content))
                        saved_files.append({
                            "type": "HTML_TEXT",
                            "file": str(txt_path),
                            "title": extracted["title"],
                            "category": extracted["category"],
                            "url": final_url,
                            "chars": len(text_content),
                            "depth": depth,
                        })

                        pages_crawled += 1

                    # Discover deeper links if within depth limit (supports up to 9 levels)
                    if depth < max_depth:
                        for next_link in extracted["links"]:
                            if next_link not in self.visited_urls and len(self.visited_urls) < (max_pages * 4):
                                self.visited_urls.add(next_link)
                                queue.append((next_link, depth + 1))

            except Exception as e:
                logger.warning("Failed to crawl %s: %s", current_url, e)

        logger.info("Crawl completed! Saved %d files to %s", len(saved_files), self.output_dir)
        return {
            "total_saved": len(saved_files),
            "files": saved_files,
            "visited_count": len(self.visited_urls),
        }


def main():
    parser = argparse.ArgumentParser(description="Deep Recursive Web Crawler for IIIT Bhagalpur")
    parser.add_argument("--max-pages", type=int, default=30, help="Maximum number of pages to download")
    parser.add_argument("--max-depth", type=int, default=4, help="Maximum crawl depth (1 to 9)")
    parser.add_argument("--delay", type=float, default=0.8, help="Polite crawl delay in seconds")
    parser.add_argument("--rebuild-index", action="store_true", help="Automatically chunk and rebuild FAISS index")
    args = parser.parse_args()

    crawler = DeepWebsiteCrawler(
        max_depth=args.max_depth,
        max_pages=args.max_pages,
        delay_seconds=args.delay,
    )
    result = crawler.crawl()
    print(f"\n[DONE] Crawled and saved {result['total_saved']} files from IIIT Bhagalpur.")

    if args.rebuild_index:
        print("\n[Ingestion] Ingesting documents into chunk database...")
        from ingestion.pipeline import IngestionPipeline
        pipeline = IngestionPipeline()
        p_res = pipeline.run()
        print(f"[Ingestion] Processed {p_res['total_documents']} documents into {p_res['total_chunks']} chunks.")

        print("\n[FAISS] Rebuilding FAISS vector index with all-MiniLM-L6-v2 embeddings...")
        from rag.vector_store import FAISSVectorStore
        store = FAISSVectorStore()
        vectors = store.build_index_from_processed_chunks()
        print(f"[FAISS] Successfully rebuilt vector index with {vectors} vectors!")


if __name__ == "__main__":
    main()
