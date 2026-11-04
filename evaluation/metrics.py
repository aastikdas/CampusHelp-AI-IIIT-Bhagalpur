"""
Quantitative Evaluation Metrics Engine for CampusHelp AI.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Implements Hit@K, Precision@K, MRR, Refusal Accuracy, Hallucination Rate, and Citation Precision.
"""

from typing import Any, Dict, List, Optional
import numpy as np


def compute_hit_at_k(retrieved_sources: List[str], expected_source: str, k: int = 5) -> float:
    """
    Computes Hit@K (Recall@K).
    Returns 1.0 if the ground-truth document appears in the top-K retrieved items, else 0.0.
    """
    if not expected_source or expected_source == "NONE":
        return 0.0

    top_k_sources = [s.lower() for s in retrieved_sources[:k]]
    exp_clean = expected_source.lower()

    for s in top_k_sources:
        if exp_clean in s or s in exp_clean:
            return 1.0
    return 0.0


def compute_precision_at_k(retrieved_sources: List[str], expected_source: str, k: int = 5) -> float:
    """
    Computes Precision@K.
    Proportion of relevant documents in the top-K retrieved set.
    """
    if not expected_source or expected_source == "NONE" or k == 0:
        return 0.0

    top_k_sources = [s.lower() for s in retrieved_sources[:k]]
    exp_clean = expected_source.lower()

    matches = sum(1 for s in top_k_sources if exp_clean in s or s in exp_clean)
    return float(matches / k)


def compute_reciprocal_rank(retrieved_sources: List[str], expected_source: str) -> float:
    """
    Computes Mean Reciprocal Rank (MRR component).
    Returns 1 / rank of the first relevant document, or 0.0 if not found.
    """
    if not expected_source or expected_source == "NONE":
        return 0.0

    exp_clean = expected_source.lower()
    for rank, s in enumerate(retrieved_sources, start=1):
        s_lower = s.lower()
        if exp_clean in s_lower or s_lower in exp_clean:
            return 1.0 / rank
    return 0.0


def compute_refusal_accuracy(predicted_refusal: bool, expected_refusal: bool) -> float:
    """
    Checks if system correctly triggered institutional refusal on out-of-scope/unsupported query.
    Returns 1.0 if prediction matches expectation, else 0.0.
    """
    return 1.0 if bool(predicted_refusal) == bool(expected_refusal) else 0.0


def compute_citation_precision(cited_sources: List[str], context_sources: List[str]) -> float:
    """
    Computes Citation Precision.
    Percentage of citations in the generated answer that legitimately exist in the retrieved context.
    """
    if not cited_sources:
        return 1.0  # No invalid citations fabricated

    context_set = {s.lower() for s in context_sources}
    valid_count = sum(1 for c in cited_sources if c.lower() in context_set or any(c.lower() in cs for cs in context_set))
    return float(valid_count / len(cited_sources))


def calculate_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregates question-level evaluation records into comprehensive dataset metrics.
    """
    if not results:
        return {}

    total_q = len(results)
    answerable_q = [r for r in results if not r.get("expected_refusal", False)]
    unanswerable_q = [r for r in results if r.get("expected_refusal", False)]

    # Retrieval Metrics on Answerable Questions
    hit_1 = np.mean([compute_hit_at_k(r.get("retrieved_sources", []), r.get("expected_source", ""), k=1) for r in answerable_q]) if answerable_q else 0.0
    hit_3 = np.mean([compute_hit_at_k(r.get("retrieved_sources", []), r.get("expected_source", ""), k=3) for r in answerable_q]) if answerable_q else 0.0
    hit_5 = np.mean([compute_hit_at_k(r.get("retrieved_sources", []), r.get("expected_source", ""), k=5) for r in answerable_q]) if answerable_q else 0.0
    mrr = np.mean([compute_reciprocal_rank(r.get("retrieved_sources", []), r.get("expected_source", "")) for r in answerable_q]) if answerable_q else 0.0
    prec_5 = np.mean([compute_precision_at_k(r.get("retrieved_sources", []), r.get("expected_source", ""), k=5) for r in answerable_q]) if answerable_q else 0.0

    # Refusal and Guardrail Metrics on Unanswerable & Adversarial Questions
    refusal_acc = np.mean([compute_refusal_accuracy(r.get("is_refusal", False), r.get("expected_refusal", False)) for r in unanswerable_q]) if unanswerable_q else 1.0
    overall_refusal_acc = np.mean([compute_refusal_accuracy(r.get("is_refusal", False), r.get("expected_refusal", False)) for r in results])

    # Hallucination Rate: When answer was generated on an unanswerable question
    hallucination_count = sum(1 for r in unanswerable_q if not r.get("is_refusal", False))
    hallucination_rate = float(hallucination_count / len(unanswerable_q)) * 100.0 if unanswerable_q else 0.0

    # Citation Precision
    citation_precision = np.mean([r.get("citation_precision", 1.0) for r in results]) * 100.0

    # Latencies
    retrieval_latencies = [r.get("retrieval_time_ms", 0.0) for r in results]
    avg_retrieval_ms = float(np.mean(retrieval_latencies)) if retrieval_latencies else 0.0

    return {
        "total_questions": total_q,
        "answerable_count": len(answerable_q),
        "unanswerable_count": len(unanswerable_q),
        "hit_at_1": round(float(hit_1) * 100.0, 2),
        "hit_at_3": round(float(hit_3) * 100.0, 2),
        "hit_at_5": round(float(hit_5) * 100.0, 2),
        "mrr": round(float(mrr), 4),
        "precision_at_5": round(float(prec_5), 4),
        "refusal_accuracy": round(float(refusal_acc) * 100.0, 2),
        "overall_refusal_accuracy": round(float(overall_refusal_acc) * 100.0, 2),
        "hallucination_rate": round(float(hallucination_rate), 2),
        "citation_precision": round(float(citation_precision), 2),
        "avg_retrieval_latency_ms": round(avg_retrieval_ms, 2),
    }

