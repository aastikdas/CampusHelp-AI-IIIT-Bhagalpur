# Unit tests for AnswerGuard, Refusal Policy, and Citation Validation.
from rag.answer_guard import AnswerGuard


def test_guard_refusal_on_empty_chunks():
    guard = AnswerGuard(similarity_threshold=0.40)
    assert guard.should_refuse([]) is True


def test_guard_refusal_on_low_confidence():
    guard = AnswerGuard(similarity_threshold=0.40)
    low_score_chunks = [{"score": 0.22, "text": "Unrelated passage"}]
    assert guard.should_refuse(low_score_chunks) is True


def test_guard_allows_high_confidence():
    guard = AnswerGuard(similarity_threshold=0.40)
    high_score_chunks = [{"score": 0.65, "text": "Mandatory attendance is 75%."}]
    assert guard.should_refuse(high_score_chunks) is False


def test_standard_refusal_message():
    guard = AnswerGuard()
    msg = guard.get_refusal_message()
    assert "I could not find reliable information about this" in msg
    assert "https://www.iiitbh.ac.in" in msg


def test_citation_validation():
    guard = AnswerGuard()
    chunks = [
        {"document_title": "Doc A", "page_number": 1},
        {"document_title": "Doc B", "page_number": 2},
    ]

    # Valid citation [Doc-1]
    valid_answer = "According to [Doc-1], students need 75% attendance."
    val_res = guard.validate_citations(valid_answer, chunks)
    assert val_res["is_valid"] is True
    assert "[Doc-1]" in val_res["valid_citations"]

    # Hallucinated citation [Doc-99]
    hallucinated_answer = "According to [Doc-99], tuition is free."
    hal_res = guard.validate_citations(hallucinated_answer, chunks)
    assert hal_res["is_valid"] is False
    assert "[Doc-99]" in hal_res["hallucinated_citations"]
