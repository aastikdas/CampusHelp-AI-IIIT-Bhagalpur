"""
HTML Text and Structure Extractor Module.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Extracts clean, boilerplate-free content from crawled HTML pages using BeautifulSoup4.
Preserves structural headings (H1-H3), lists, tables, and section hierarchies.
"""

import re
from pathlib import Path
from typing import Dict, Any, List, Union, Optional
from bs4 import BeautifulSoup, Tag, NavigableString


class HTMLExtractor:
    """Extracts clean text and structural content from HTML pages while removing boilerplate."""

    BOILERPLATE_TAGS = [
        "script",
        "style",
        "nav",
        "footer",
        "header",
        "aside",
        "noscript",
        "svg",
        "form",
        "button",
        "iframe",
        "select",
    ]

    def __init__(self, boilerplate_tags: Optional[List[str]] = None):
        self.boilerplate_tags = boilerplate_tags or self.BOILERPLATE_TAGS

    @staticmethod
    def _clean_whitespace(text: str) -> str:
        """Normalizes spaces and multiple blank lines."""
        text = text.replace("\xa0", " ").replace("\r", "")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _extract_table(self, table_tag: Tag) -> str:
        """Converts an HTML table into readable markdown/plain-text table representation."""
        rows = []
        for tr in table_tag.find_all("tr"):
            cells = [self._clean_whitespace(td.get_text()) for td in tr.find_all(["th", "td"])]
            if cells and any(cells):
                rows.append(" | ".join(cells))
        if rows:
            return "\n[Table Data]:\n" + "\n".join(rows) + "\n"
        return ""

    def extract(
        self,
        html_content_or_path: Union[str, Path, bytes],
        source_url: str = "",
        custom_title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Parses HTML and extracts structured content.

        Returns:
            dict containing:
                - title: Page title or main heading
                - source_url: URL or file source
                - headings: List of major headings (H1-H3)
                - sections: List of section dicts ({heading, content})
                - clean_text: Full clean text
                - char_count: Total characters
                - tables_extracted: Count of parsed tables
        """
        if isinstance(html_content_or_path, (str, Path)) and Path(str(html_content_or_path)).is_file():
            with open(html_content_or_path, "r", encoding="utf-8", errors="replace") as f:
                raw_html = f.read()
        elif isinstance(html_content_or_path, bytes):
            raw_html = html_content_or_path.decode("utf-8", errors="replace")
        else:
            raw_html = str(html_content_or_path)

        soup = BeautifulSoup(raw_html, "html.parser")

        # Determine Page Title
        title = custom_title
        if not title:
            title_tag = soup.find("title")
            if title_tag and title_tag.string:
                title = title_tag.string.strip()
            elif h1 := soup.find("h1"):
                title = h1.get_text().strip()
            else:
                title = "IIIT Bhagalpur Web Page"

        # Strip standard boilerplate elements
        for tag_name in self.boilerplate_tags:
            for el in soup.find_all(tag_name):
                el.decompose()

        # Remove elements with common boilerplate classes or IDs
        boilerplate_patterns = re.compile(
            r"(sidebar|navigation|menu|footer|top-bar|copyright|breadcrumb|social-share)",
            re.I,
        )
        for el in soup.find_all(attrs={"class": boilerplate_patterns}):
            el.decompose()
        for el in soup.find_all(attrs={"id": boilerplate_patterns}):
            el.decompose()

        # Locate primary content container if available
        main_content = (
            soup.find("main")
            or soup.find("article")
            or soup.find(attrs={"role": "main"})
            or soup.find(class_=re.compile(r"(content|page-content|entry-content|main-body)", re.I))
            or soup.body
            or soup
        )

        headings: List[str] = []
        sections: List[Dict[str, str]] = []
        tables_count = 0
        current_heading = title
        current_block: List[str] = []

        for element in main_content.find_all(["h1", "h2", "h3", "p", "ul", "ol", "table"]):
            tag_name = element.name.lower()

            if tag_name in ["h1", "h2", "h3"]:
                h_text = self._clean_whitespace(element.get_text())
                if h_text:
                    if current_block:
                        sections.append({
                            "heading": current_heading,
                            "content": self._clean_whitespace("\n".join(current_block)),
                        })
                        current_block = []
                    current_heading = h_text
                    headings.append(h_text)
                    current_block.append(f"\n### {h_text}\n")

            elif tag_name == "table":
                table_str = self._extract_table(element)
                if table_str:
                    tables_count += 1
                    current_block.append(table_str)

            elif tag_name in ["ul", "ol"]:
                items = []
                for li in element.find_all("li", recursive=False):
                    li_text = self._clean_whitespace(li.get_text())
                    if li_text:
                        items.append(f"• {li_text}")
                if items:
                    current_block.append("\n" + "\n".join(items) + "\n")

            elif tag_name == "p":
                p_text = self._clean_whitespace(element.get_text())
                if p_text:
                    current_block.append(p_text)

        # Flush remaining section
        if current_block:
            sections.append({
                "heading": current_heading,
                "content": self._clean_whitespace("\n".join(current_block)),
            })

        # Aggregated clean text
        if sections:
            full_text = "\n\n".join(s["content"] for s in sections if s["content"])
        else:
            full_text = self._clean_whitespace(main_content.get_text())

        return {
            "title": title,
            "source_url": source_url,
            "headings": headings,
            "sections": sections,
            "clean_text": full_text,
            "char_count": len(full_text),
            "tables_extracted": tables_count,
        }
