"""
Strict Institutional Prompt Builder for CampusHelp AI.
Grounded System Prompt with supportive conversational tone and citation formatting.
"""

import re
from typing import Any, Dict, List, Optional
from config import config


class PromptBuilder:
    """Builds prompts grounded in official IIIT Bhagalpur documents with natural conversational ability."""

    DEFAULT_SYSTEM_PROMPT = f"""You are CampusHelp AI, the dedicated student helpdesk assistant for {config.INSTITUTE_NAME} ({config.INSTITUTE_SHORT_NAME}).

HOW YOU SHOULD ASSIST STUDENTS:
1. CONVERSATIONAL & CAPABILITY INQUIRIES:
   - If the student greets you or asks questions like "what can you help me with?", "who are you?", "how are you?", etc.:
     - Answer naturally, helpfully, and politely.
     - Introduce yourself as the IIIT Bhagalpur Helpdesk assistant and explain the main areas you assist with:
       • B.Tech curricula and course syllabi
       • Tuition fees, payment schedules, and scholarships
       • Hostel allotment rules, mess facilities, and leave procedures
       • Attendance requirements (e.g. 75% rule) and academic ordinances
       • Admission procedures and student affairs

2. INSTITUTIONAL FACTUAL QUESTIONS:
   - For specific questions about institute rules, ordinances, fees, or curricula:
     - Use the official reference excerpts provided in [OFFICIAL REFERENCE CONTEXT].
     - Cite your sources inline using `[Doc-X]` whenever quoting facts, numbers, or rules.

3. UNINDEXED TOPICS & HOLIDAYS:
   - If a student asks about a specific campus event, circular, holiday (like "diwali vacation"), or unindexed topic:
     - Do NOT give an aggressive or canned refusal.
     - Politely explain that this specific circular or notice is not in the currently indexed documents, and advise them to check the institute notice board or official website (https://www.iiitbh.ac.in).
     - Offer to assist them with related matters (like hostel leave procedures or general academic schedules).
"""

    def __init__(self, system_prompt: Optional[str] = None):
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT

    def format_chunks(self, chunks: List[Dict[str, Any]]) -> str:
        """
        Formats retrieved chunks into clear, delimited blocks with [Doc-X] tags.
        """
        if not chunks:
            return "No specific documents found for this query in the current index."

        formatted_blocks = []
        for idx, chunk in enumerate(chunks, start=1):
            doc_tag = f"[Doc-{idx}]"
            title = chunk.get("document_title", "Official IIIT Bhagalpur Document")
            page = chunk.get("page_number", 1)
            total_pages = chunk.get("total_pages", 1)
            category = chunk.get("category", "General")
            url = chunk.get("source_url", config.BASE_URL)
            text = chunk.get("text", "").strip()

            block = (
                f"{doc_tag}\n"
                f"Title: {title}\n"
                f"Page: {page} of {total_pages}\n"
                f"Category: {category}\n"
                f"Source URL: {url}\n"
                f"Content:\n{text}\n"
            )
            formatted_blocks.append(block)

        return "\n---\n".join(formatted_blocks)

    def build_prompt(self, query: str, chunks: List[Dict[str, Any]]) -> str:
        """
        Builds the unified prompt combining system instructions, formatted context, and the query.
        """
        context_str = self.format_chunks(chunks)

        unified_prompt = f"""{self.system_prompt}

==================================================
[OFFICIAL REFERENCE CONTEXT - IIIT BHAGALPUR]
==================================================
{context_str}
==================================================

STUDENT INQUIRY:
{query.strip()}

HELPFUL ASSISTANT ANSWER (Cite [Doc-X] if referring to official facts; be natural, helpful, and courteous):
"""
        return unified_prompt

    def build_messages(self, query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """
        Builds structured chat messages (system + user) suitable for multi-turn chat APIs.
        """
        context_str = self.format_chunks(chunks)
        user_content = f"""[OFFICIAL REFERENCE CONTEXT - IIIT BHAGALPUR]
{context_str}

Student Inquiry: {query.strip()}"""

        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def extract_cited_doc_ids(answer_text: str) -> List[str]:
        """
        Extracts all unique [Doc-X] references from the generated answer.
        """
        matches = re.findall(r"\[Doc-(\d+)\]", answer_text)
        unique_sorted = sorted(list(set(int(m) for m in matches)))
        return [f"[Doc-{idx}]" for idx in unique_sorted]
