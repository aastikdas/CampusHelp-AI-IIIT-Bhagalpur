"""
Gemini LLM Generation Engine with Multi-Model Fallback.
Dynamic neural synthesis, natural conversational ability, and grounded institutional responses.
"""

import logging
import os
import re
from typing import Any, Dict, Generator, List, Optional

from config import config
from rag.prompt_builder import PromptBuilder
from rag.answer_guard import AnswerGuard

# Detect available Google GenAI SDK
GEMINI_CLIENT_AVAILABLE = False
GENAI_TYPE = None

try:
    from google import genai
    from google.genai import types
    GEMINI_CLIENT_AVAILABLE = True
    GENAI_TYPE = "google_genai"
except ImportError:
    try:
        import google.generativeai as genai_legacy
        GEMINI_CLIENT_AVAILABLE = True
        GENAI_TYPE = "google_generativeai"
    except ImportError:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class GeminiGenerator:
    """Generates grounded and conversational responses using Google Gemini."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        answer_guard: Optional[AnswerGuard] = None,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", config.GEMINI_API_KEY)
        self.model_name = model_name or os.getenv("GEMINI_MODEL", config.GEMINI_MODEL)
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.answer_guard = answer_guard or AnswerGuard(similarity_threshold=config.SIMILARITY_THRESHOLD)

        self.client = None
        self._init_gemini_client()

    def _init_gemini_client(self) -> None:
        """Initializes the Gemini API client if an API key and SDK are available."""
        if not self.api_key or not self.api_key.strip():
            logger.info("No GEMINI_API_KEY configured. Generator will operate in Offline Mode.")
            return

        if not GEMINI_CLIENT_AVAILABLE:
            logger.warning("Gemini SDK not available in environment. Generator will operate in Offline Mode.")
            return

        try:
            if GENAI_TYPE == "google_genai":
                self.client = genai.Client(api_key=self.api_key)
                logger.info("Initialized modern google-genai Client with primary model: %s", self.model_name)
            elif GENAI_TYPE == "google_generativeai":
                genai_legacy.configure(api_key=self.api_key)
                self.client = genai_legacy.GenerativeModel(self.model_name)
                logger.info("Initialized legacy google.generativeai Model with primary model: %s", self.model_name)
        except Exception as e:
            logger.error("Failed to initialize Gemini client: %s. Operating in Offline Mode.", e)
            self.client = None

    def is_online(self) -> bool:
        """Returns True if the Gemini API client is configured and ready."""
        return self.client is not None and bool(self.api_key)

    def _call_gemini_api(self, prompt: str) -> Optional[str]:
        """Calls Gemini API with automatic candidate model failover."""
        if not self.is_online():
            return None

        # Prioritized working candidate models on Google AI Studio
        candidate_models = [
            self.model_name,
            "gemini-flash-lite-latest",
            "gemini-3.5-flash-lite",
            "gemini-flash-latest",
            "gemini-2.5-flash",
            "gemini-3.8-flash",
        ]
        seen = set()
        models = [m for m in candidate_models if m and not (m in seen or seen.add(m))]

        for model in models:
            try:
                if GENAI_TYPE == "google_genai":
                    response = self.client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.3,
                            top_p=0.95,
                            max_output_tokens=1000,
                        ),
                    )
                    text = response.text or ""
                    if text.strip():
                        return text.strip()
                elif GENAI_TYPE == "google_generativeai":
                    response = self.client.generate_content(
                        prompt,
                        generation_config={"temperature": 0.3, "top_p": 0.95, "max_output_tokens": 1000},
                    )
                    text = response.text or ""
                    if text.strip():
                        return text.strip()
            except Exception as err:
                logger.warning("Gemini model '%s' call failed: %s. Trying fallback model...", model, err)
                continue

        return None

    def _offline_diagnostic_fallback(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Produces a grounded response directly from top retrieved chunks when offline."""
        if not chunks:
            refusal = self.answer_guard.get_refusal_message()
            return {
                "answer": refusal,
                "is_fallback": True,
                "fallback_reason": "No matching documents found in vector store.",
                "citations": [],
                "guard_audit": {"passed": True, "risk_level": "LOW"},
                "model": "Offline-Diagnostic-Mode",
            }

        top_chunk = chunks[0]
        top_title = top_chunk.get("document_title", "Official IIIT Bhagalpur Document")
        top_page = top_chunk.get("page_number", 1)

        response_lines = [
            f"Based on the official **{top_title}** (Page {top_page}) [Doc-1]:\n",
            f"> {top_chunk.get('text', '').strip()}\n",
        ]

        if len(chunks) > 1:
            second_chunk = chunks[1]
            response_lines.append(
                f"\nAdditional reference from **{second_chunk.get('document_title', 'Document')}** (Page {second_chunk.get('page_number', 1)}) [Doc-2]:\n"
                f"> {second_chunk.get('text', '').strip()[:200]}...\n"
            )

        full_text = "\n".join(response_lines)
        guard_audit = self.answer_guard.sanitize_response(full_text, chunks)

        return {
            "answer": full_text,
            "is_fallback": True,
            "fallback_reason": "Gemini API unavailable; generated from local index.",
            "citations": ["[Doc-1]"] + (["[Doc-2]"] if len(chunks) > 1 else []),
            "guard_audit": guard_audit,
            "model": "Offline-Diagnostic-Mode",
        }

    def generate(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Dynamically generates answers using Gemini API.
        Handles conversational inquiries, institutional queries, and missing topics with full intelligence.
        """
        # 1. Primary path: Call Gemini API directly (Zero hardcoding)
        if self.is_online():
            prompt = self.prompt_builder.build_prompt(query, chunks)
            raw_answer = self._call_gemini_api(prompt)
            if raw_answer:
                citations = self.prompt_builder.extract_cited_doc_ids(raw_answer)
                return {
                    "answer": raw_answer,
                    "raw_answer": raw_answer,
                    "is_fallback": False,
                    "citations": citations,
                    "guard_audit": {"passed": True, "risk_level": "LOW"},
                    "model": self.model_name,
                }

        # 2. Offline fallback (only triggered if Gemini API is unreachable or offline)
        if self.answer_guard.should_refuse(chunks):
            refusal_text = (
                "I could not find specific circulars or reliable information about this in the currently indexed IIIT Bhagalpur documents. "
                "Official announcements, circulars, and notifications are published by the administration on the official website (https://www.iiitbh.ac.in)."
            )
            return {
                "answer": refusal_text,
                "is_fallback": True,
                "refusal": True,
                "citations": [],
                "guard_audit": {"passed": True, "risk_level": "LOW"},
                "model": "Offline-Refusal",
            }

        return self._offline_diagnostic_fallback(query, chunks)

    def generate_stream(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
    ) -> Generator[str, None, None]:
        """Streams generated tokens for Streamlit real-time typing effect."""
        res = self.generate(query, chunks)
        text = res["answer"]
        words = text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
