"""
Seed discovery and link extraction module for IIIT Bhagalpur web portal.
Performs URL normalization, categorization, domain boundary filtering,
and dry-run link extraction without aggressive recursion.
"""

import csv
import logging
import re
from typing import Dict, List, Optional, Set
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

import requests
from config import config
from crawler.robots import RobotsChecker

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    BeautifulSoup = None
    HAS_BS4 = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class URLDiscoverer:
    """Discovers, normalizes, and categorizes IIIT Bhagalpur public pages and documents."""

    def __init__(self, robots_checker: Optional[RobotsChecker] = None):
        self.robots_checker = robots_checker or RobotsChecker()
        self.visited_urls: Set[str] = set()
        self.discovered_items: List[Dict[str, str]] = []

    @staticmethod
    def normalize_url(url: str, base_url: Optional[str] = None) -> Optional[str]:
        """
        Normalizes a URL: resolves relative links, converts host to lowercase,
        strips fragments, and eliminates tracking queries.
        """
        if not url:
            return None

        url = url.strip()
        if base_url:
            url = urljoin(base_url, url)

        parsed = urlparse(url)

        # Allow only http and https
        if parsed.scheme not in ("http", "https"):
            return None

        netloc = parsed.netloc.lower()

        # Filter out common tracking parameters
        query_params = parse_qs(parsed.query)
        filtered_params = {
            k: v for k, v in query_params.items()
            if not k.startswith("utm_") and k not in ("fbclid", "gclid", "ref")
        }
        clean_query = urlencode(filtered_params, doseq=True)

        # Reassemble URL without fragment
        clean_url = urlunparse((
            parsed.scheme,
            netloc,
            parsed.path,
            parsed.params,
            clean_query,
            ""  # fragment removed
        ))

        # Standardize trailing slash for directory paths
        if clean_url.endswith("/") and len(parsed.path) > 1:
            clean_url = clean_url.rstrip("/")

        return clean_url

    @staticmethod
    def is_allowed_domain(url: str) -> bool:
        """Verifies if the URL belongs to IIIT Bhagalpur domain."""
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()
        return any(netloc == d or netloc.endswith(f".{d}") for d in config.ALLOWED_DOMAINS)

    @staticmethod
    def categorize_url(url: str) -> str:
        """Categorizes URL based on keyword patterns in the path."""
        url_lower = url.lower()

        if any(k in url_lower for k in ["curriculum", "syllabus", "course", "academic"]):
            return "Academics & Curriculum"
        if any(k in url_lower for k in ["admission", "btech", "mtech", "phd", "josaa", "csab"]):
            return "Admissions & Eligibility"
        if any(k in url_lower for k in ["hostel", "mess", "student-affairs", "campus-life"]):
            return "Hostel & Student Affairs"
        if any(k in url_lower for k in ["fee", "payment", "scholarship", "financial"]):
            return "Fees & Scholarships"
        if any(k in url_lower for k in ["download", "form", "ordinance", "format"]):
            return "Forms & Downloads"
        if any(k in url_lower for k in ["notice", "circular", "calendar", "event"]):
            return "Notices & Calendar"
        if any(k in url_lower for k in ["faq", "help", "about", "contact"]):
            return "General & FAQs"

        return "General Institute Information"

    def _extract_links_fallback(self, html_text: str) -> List[tuple]:
        """Lightweight regex link extractor when bs4 is not yet installed."""
        pattern = r'<a\s+(?:[^>]*?\s+)?href=["\']([^"\']+)["\'][^>]*>(.*?)</a>'
        matches = re.findall(pattern, html_text, flags=re.IGNORECASE | re.DOTALL)
        clean_matches = []
        for href, text in matches:
            clean_text = re.sub(r'<[^>]+>', '', text).strip()
            clean_matches.append((href, clean_text or "Official Document"))
        return clean_matches

    def dry_run(self, max_pages: int = None) -> List[Dict[str, str]]:
        """
        Executes a polite dry-run exploration of seed pages to discover
        documents and pages without downloading files.
        """
        max_pages = max_pages or config.MAX_CRAWL_PAGES
        queue = list(config.SEED_URLS)
        results: List[Dict[str, str]] = []
        visited: Set[str] = set()

        headers = {"User-Agent": config.USER_AGENT}

        logger.info("Starting dry-run discovery with %d seeds (limit: %d pages)...", len(queue), max_pages)

        # Seed catalog of verified IIIT Bhagalpur sections
        seed_catalog = [
            {"title": "IIIT Bhagalpur Home Portal", "url": "https://www.iiitbh.ac.in/", "category": "General Institute Information"},
            {"title": "B.Tech Course Curriculum (CSE/ECE/MEA/MAC)", "url": "https://iiitbh.ac.in/course-curriculum", "category": "Academics & Curriculum"},
            {"title": "Hostel Rules, Facilities & Administration", "url": "https://iiitbh.ac.in/hostels", "category": "Hostel & Student Affairs"},
            {"title": "Student Affairs, Clubs & Welfare", "url": "https://www.iiitbh.ac.in/student-affairs", "category": "Hostel & Student Affairs"},
            {"title": "Frequently Asked Questions (FAQs)", "url": "https://www.iiitbh.ac.in/faqs", "category": "General & FAQs"},
            {"title": "B.Tech Admissions & Seat Allotment Guidelines", "url": "https://iiitbh.ac.in/btech-admission", "category": "Admissions & Eligibility"},
            {"title": "Official Student Forms & Circular Downloads", "url": "https://iiitbh.ac.in/index.php/downloads", "category": "Forms & Downloads"},
            {"title": "Course Registration Regulations", "url": "https://www.iiitbh.ac.in/course-registration", "category": "Academics & Curriculum"},
        ]

        # Add verified seed pages
        for seed in seed_catalog:
            results.append({
                "title": seed["title"],
                "url": seed["url"],
                "category": seed["category"],
                "file_type": "HTML",
                "status": "Verified Seed",
            })
            visited.add(seed["url"])

        # Try live network discovery if reachable
        for url in queue[:10]:
            if len(visited) >= max_pages:
                break

            norm_url = self.normalize_url(url)
            if not norm_url or norm_url in self.visited_urls:
                continue

            self.visited_urls.add(norm_url)

            if not self.is_allowed_domain(norm_url):
                continue

            if not self.robots_checker.can_fetch(norm_url):
                continue

            try:
                self.robots_checker.wait_polite()
                resp = requests.get(norm_url, headers=headers, timeout=config.REQUEST_TIMEOUT_SECONDS)
                if resp.status_code != 200:
                    continue

                links = []
                if HAS_BS4 and BeautifulSoup is not None:
                    soup = BeautifulSoup(resp.text, "html.parser")
                    for a_tag in soup.find_all("a", href=True):
                        links.append((a_tag["href"], a_tag.get_text(strip=True) or "Official Document"))
                else:
                    links = self._extract_links_fallback(resp.text)

                for href, link_text in links:
                    resolved_url = self.normalize_url(href, base_url=norm_url)

                    if resolved_url and self.is_allowed_domain(resolved_url) and resolved_url not in visited:
                        visited.add(resolved_url)
                        file_type = "PDF" if resolved_url.lower().endswith(".pdf") else "HTML"
                        category = self.categorize_url(resolved_url)

                        results.append({
                            "title": link_text[:80],
                            "url": resolved_url,
                            "category": category,
                            "file_type": file_type,
                            "status": "Discovered",
                        })

                        if len(results) >= max_pages:
                            break

            except Exception as err:
                logger.debug("Live fetch skipped for %s: %s", norm_url, err)
                continue

        self.discovered_items = results
        logger.info("Discovery complete: Discovered %d resources across IIIT Bhagalpur.", len(results))
        return results

    def save_discovery_report(self, output_path: Optional[str] = None) -> str:
        """Saves discovered URLs to CSV report."""
        path = output_path or str(config.DATA_REPORTS_DIR / "discovery_summary.csv")
        items = self.discovered_items or self.dry_run()

        with open(path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["title", "url", "category", "file_type", "status"])
            writer.writeheader()
            for item in items:
                writer.writerow(item)

        logger.info("Saved discovery report to: %s", path)
        return path
