"""
Answer Guardrails and Hallucination Detection Engine.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Phase 4 Deliverable: Institutional Refusal, Citation Validation, Hallucination Auditing, and Information Recency.
"""

import re
from typing import Any, Dict, List, Optional, Set
from config import config


class AnswerGuard:
    """Enforces institutional safety guardrails, citation verification, and hallucination detection."""

    DEFAULT_REFUSAL_MESSAGE = (
        "I could not find reliable information about this in the currently indexed IIIT Bhagalpur documents. "
        "Please check the official website (https://www.iiitbh.ac.in) or contact the relevant institute office."
    )

    def __init__(self, similarity_threshold: float = config.SIMILARITY_THRESHOLD):
        self.similarity_threshold = similarity_threshold

    def get_refusal_message(self) -> str:
        """Returns the standardized institutional refusal message."""
        return self.DEFAULT_REFUSAL_MESSAGE

    def should_refuse(
        self,
        chunks: List[Dict[str, Any]],
        threshold: Optional[float] = None,
    ) -> bool:
        """
        Determines whether the chatbot must refuse to answer.
        Refuses if:
        1. No chunks retrieved from the vector store.
        2. Top chunk similarity score is below the confidence threshold.
        """
        if not chunks:
            return True

        min_score = threshold if threshold is not None else self.similarity_threshold
        top_score = max((float(c.get("score", 0.0)) for c in chunks), default=0.0)
        return top_score < min_score

    def validate_citations(
        self,
        answer: str,
        context_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Verifies that every [Doc-X] cited by the LLM corresponds to an actual retrieved chunk.
        Catches citation hallucinations where the model invents document references.
        """
        num_docs = len(context_chunks)
        cited_tags = re.findall(r"\[Doc-(\d+)\]", answer)

        valid_citations: List[str] = []
        hallucinated_citations: List[str] = []

        for tag_str in cited_tags:
            doc_idx = int(tag_str)
            tag_name = f"[Doc-{doc_idx}]"
            if 1 <= doc_idx <= num_docs:
                if tag_name not in valid_citations:
                    valid_citations.append(tag_name)
            else:
                if tag_name not in hallucinated_citations:
                    hallucinated_citations.append(tag_name)

        is_valid = len(hallucinated_citations) == 0
        has_citations = len(valid_citations) > 0

        return {
            "is_valid": is_valid,
            "has_citations": has_citations,
            "valid_citations": valid_citations,
            "hallucinated_citations": hallucinated_citations,
            "total_cited": len(cited_tags),
            "available_docs_count": num_docs,
        }

    def detect_potential_hallucination(
        self,
        answer: str,
        context_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Audits the generated answer for numeric and factual claims (monetary amounts,
        percentages, credit numbers) that do not appear in the retrieved context.
        """
        context_text = " ".join([c.get("text", "") for c in context_chunks]).lower()

        # 1. Audit Currency / Fee Figures (e.g., Rs. 1,08,000, Rs 15000, 39 LPA)
        currency_claims = re.findall(r"(?:rs\.?|inr|₹)\s*[\d,]+|\b\d+(?:\.\d+)?\s*(?:lpa|crore|lakh)", answer, re.IGNORECASE)
        unverified_currencies = []
        for curr in currency_claims:
            # Clean digits
            nums = re.findall(r"\d+", curr)
            if nums and not any(n in context_text for n in nums):
                unverified_currencies.append(curr.strip())

        # 2. Audit Percentages (e.g., 75%, 65%, 50%)
        percentage_claims = re.findall(r"\b\d+(?:\.\d+)?%", answer)
        unverified_percentages = []
        for pct in percentage_claims:
            if pct not in context_text and pct.replace("%", "") not in context_text:
                unverified_percentages.append(pct)

        # 3. Overall Risk Assessment
        risk_flags = len(unverified_currencies) + len(unverified_percentages)
        risk_level = "LOW"
        if risk_flags >= 2:
            risk_level = "HIGH"
        elif risk_flags == 1:
            risk_level = "MEDIUM"

        return {
            "risk_level": risk_level,
            "risk_flags_count": risk_flags,
            "unverified_currencies": unverified_currencies,
            "unverified_percentages": unverified_percentages,
            "is_clean": risk_flags == 0,
        }

    def check_information_recency(
        self,
        context_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Inspects retrieved documents to assess whether information reflects the current
        academic session (Autumn 2026) or older archived circulars.
        """
        years_found: Set[int] = set()
        has_current_session = False

        for chunk in context_chunks:
            full_content = (chunk.get("document_title", "") + " " + chunk.get("text", "")).lower()
            if "autumn 2026" in full_content or "2026" in full_content:
                has_current_session = True

            years = re.findall(r"\b(20[12]\d)\b", full_content)
            for y in years:
                years_found.add(int(y))

        sorted_years = sorted(list(years_found))
        if has_current_session or 2026 in sorted_years:
            recency_label = "Current Academic Session (Autumn 2026)"
            is_recent = True
            warning = None
        elif sorted_years and max(sorted_years) < 2026:
            recency_label = f"Archived / Prior Session ({max(sorted_years)})"
            is_recent = False
            warning = f"Notice: Official documents reference academic year {max(sorted_years)}. Verify if updated guidelines apply for 2026."
        else:
            recency_label = "Standard Institutional Policy"
            is_recent = True
            warning = None

        return {
            "recency_label": recency_label,
            "is_recent": is_recent,
            "years_referenced": sorted_years,
            "warning": warning,
        }

    def sanitize_response(
        self,
        answer: str,
        context_chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Runs full guardrail audit pipeline on a candidate answer:
        1. Checks citation validity.
        2. Detects factual hallucinations.
        3. Assesses temporal recency.
        4. Injects cautionary warnings or triggers refusal if safety thresholds fail.
        """
        citation_audit = self.validate_citations(answer, context_chunks)
        hallucination_audit = self.detect_potential_hallucination(answer, context_chunks)
        recency_audit = self.check_information_recency(context_chunks)

        final_text = answer
        warnings: List[str] = []

        if not citation_audit["is_valid"]:
            hallucinated = ", ".join(citation_audit["hallucinated_citations"])
            warnings.append(f"⚠️ Citation Guard Alert: Model cited nonexistent references ({hallucinated}).")

        if hallucination_audit["risk_level"] == "HIGH":
            warnings.append("⚠️ Factual Audit Alert: High concentration of unverified figures detected.")

        if recency_audit["warning"]:
            warnings.append(f"ℹ️ {recency_audit['warning']}")

        # Prepend or append warnings if present
        if warnings:
            warning_banner = "\n\n> " + "\n> ".join(warnings) + "\n\n"
            final_text = final_text + warning_banner

        return {
            "sanitized_text": final_text,
            "citation_audit": citation_audit,
            "hallucination_audit": hallucination_audit,
            "recency_audit": recency_audit,
            "passed": citation_audit["is_valid"] and hallucination_audit["risk_level"] != "HIGH",
        }

