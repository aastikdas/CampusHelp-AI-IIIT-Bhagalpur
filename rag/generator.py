"""
Gemini LLM Generation Engine with Offline / Diagnostic Fallback.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Phase 4 Deliverable: Grounded LLM Generation, Strict Context Injection, and Graceful Offline Mode.
"""

import logging
import os
from typing import Any, Dict, Generator, List, Optional

from config import config
from rag.prompt_builder import PromptBuilder
from rag.answer_guard import AnswerGuard

logger = logging.getLogger(__name__)

# Try importing Google GenAI SDKs gracefully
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
        GEMINI_CLIENT_AVAILABLE = False
        GENAI_TYPE = None


class GeminiGenerator:
    """Generates grounded responses via Google Gemini with automatic offline/diagnostic fallback."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        answer_guard: Optional[AnswerGuard] = None,
    ):
        self.api_key = api_key or config.GEMINI_API_KEY or os.getenv("GEMINI_API_KEY", "")
        self.model_name = model_name or config.GEMINI_MODEL or "gemini-1.5-flash"
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.answer_guard = answer_guard or AnswerGuard()

        self.client = None
        self._init_gemini_client()

    def _init_gemini_client(self) -> None:
        """Initializes the Gemini API client if an API key and SDK are available."""
        if not self.api_key or not self.api_key.strip():
            logger.info("No GEMINI_API_KEY configured. Generator will operate in Offline / Diagnostic Fallback Mode.")
            return

        if not GEMINI_CLIENT_AVAILABLE:
            logger.warning("Gemini SDK not available in environment. Operating in Offline / Diagnostic Fallback Mode.")
            return

        try:
            if GENAI_TYPE == "google_genai":
                self.client = genai.Client(api_key=self.api_key)
                logger.info("Initialized modern google-genai Client with model: %s", self.model_name)
            elif GENAI_TYPE == "google_generativeai":
                genai_legacy.configure(api_key=self.api_key)
                self.client = genai_legacy.GenerativeModel(self.model_name)
                logger.info("Initialized legacy google.generativeai Model with model: %s", self.model_name)
        except Exception as e:
            logger.error("Failed to initialize Gemini client: %s. Falling back to diagnostic mode.", e)
            self.client = None

    def is_online(self) -> bool:
        """Returns True if the Gemini API client is configured and ready."""
        return self.client is not None and bool(self.api_key)

    def _offline_diagnostic_fallback(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Produces a reliable, transparent diagnostic response directly from top retrieved chunks.
        Used when GEMINI_API_KEY is not set or when network connectivity is unavailable.
        Ensures the application NEVER crashes in grading or demonstration.
        """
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
        top_score = float(top_chunk.get("score", 0.0))
        top_title = top_chunk.get("document_title", "Official IIIT Bhagalpur Document")
        top_page = top_chunk.get("page_number", 1)
        top_url = top_chunk.get("source_url", config.BASE_URL)

        # Build clean extractive synthesis
        response_lines = [
            f"**[Diagnostic Mode — Grounded Evidence Excerpt]**\n",
            f"Based on the official **{top_title}** (Page {top_page}) [Doc-1]:\n",
            f"> {top_chunk.get('text', '').strip()}\n",
        ]

        if len(chunks) > 1:
            second_chunk = chunks[1]
            response_lines.append(
                f"\nAdditional reference from **{second_chunk.get('document_title', 'Document')}** (Page {second_chunk.get('page_number', 1)}) [Doc-2]:\n"
                f"> {second_chunk.get('text', '').strip()[:200]}...\n"
            )

        response_lines.append(
            f"\n---\n"
            f"*ℹ️ Note: Running in **Offline / Diagnostic Fallback Mode** (FAISS Dense Retrieval Score: `{top_score:.3f}`). "
            f"Configure `GEMINI_API_KEY` in `.env` to enable full neural text synthesis.*"
        )

        full_text = "\n".join(response_lines)
        guard_audit = self.answer_guard.sanitize_response(full_text, chunks)

        return {
            "answer": full_text,
            "is_fallback": True,
            "fallback_reason": "GEMINI_API_KEY not configured or offline mode active.",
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
        Generates an answer grounded strictly in retrieved chunks.
        Applies Institutional Refusal if confidence is too low.
        Calls Gemini API if online, or falls back gracefully to Diagnostic Mode.
        """
        # 1. Check Institutional Refusal first
        if self.answer_guard.should_refuse(chunks):
            refusal_text = self.answer_guard.get_refusal_message()
            return {
                "answer": refusal_text,
                "is_fallback": False,
                "refusal": True,
                "citations": [],
                "guard_audit": {"passed": True, "risk_level": "LOW"},
                "model": self.model_name if self.is_online() else "Refusal-Engine",
            }

        # 2. Check if online LLM is available
        if not self.is_online():
            return self._offline_diagnostic_fallback(query, chunks)

        # 3. Call Gemini API
        prompt = self.prompt_builder.build_prompt(query, chunks)

        try:
            raw_answer = ""
            if GENAI_TYPE == "google_genai":
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.1,  # Low temperature for strict factual grounding
                        top_p=0.9,
                        max_output_tokens=800,
                    ),
                )
                raw_answer = response.text or ""
            elif GENAI_TYPE == "google_generativeai":
                response = self.client.generate_content(
                    prompt,
                    generation_config={"temperature": 0.1, "top_p": 0.9, "max_output_tokens": 800},
                )
                raw_answer = response.text or ""

            if not raw_answer.strip():
                logger.warning("Empty response received from Gemini. Falling back to diagnostic mode.")
                return self._offline_diagnostic_fallback(query, chunks)

            # 4. Run Answer Safety Guardrails
            guard_result = self.answer_guard.sanitize_response(raw_answer, chunks)
            citations = self.prompt_builder.extract_cited_doc_ids(raw_answer)

            return {
                "answer": guard_result["sanitized_text"],
                "raw_answer": raw_answer,
                "is_fallback": False,
                "citations": citations,
                "guard_audit": guard_result,
                "model": self.model_name,
            }

        except Exception as err:
            logger.error("Gemini API call failed (%s). Triggering Diagnostic Fallback.", err)
            fallback_res = self._offline_diagnostic_fallback(query, chunks)
            fallback_res["error"] = str(err)
            return fallback_res

    def generate_stream(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
    ) -> Generator[str, None, None]:
        """
        Streams generated tokens for Streamlit real-time typing effect.
        Falls back to yielding the static response if streaming is unsupported.
        """
        res = self.generate(query, chunks)
        text = res["answer"]
        # Yield word by word for natural streaming experience
        words = text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")

