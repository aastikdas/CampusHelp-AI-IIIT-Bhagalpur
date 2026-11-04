"""
Automated Test Runner for CampusHelp AI.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Runs all unit and integration tests using Python's built-in unittest framework.
Zero external dependency required.
"""

import sys
import unittest
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Import test functions
from tests.test_crawler_safety import (
    test_url_normalization,
    test_domain_boundary_enforcement,
    test_robots_checker_fallback,
)
from tests.test_chunker import (
    test_chunker_basic_splitting,
    test_chunker_overlap_presence,
    test_empty_text_chunking,
)
from tests.test_retriever import (
    test_embedding_engine_output,
    test_faiss_vector_store_persistence,
    test_semantic_retriever_query,
    test_baseline_keyword_search,
)
from tests.test_answer_guard import (
    test_guard_refusal_on_empty_chunks,
    test_guard_refusal_on_low_confidence,
    test_guard_allows_high_confidence,
    test_standard_refusal_message,
    test_citation_validation,
)


class CampusHelpAITestSuite(unittest.TestCase):
    """Aggregated test suite for all CampusHelp AI modules."""

    # Crawler tests
    def test_crawler_url_normalization(self):
        test_url_normalization()

    def test_crawler_domain_boundary(self):
        test_domain_boundary_enforcement()

    def test_crawler_robots_checker(self):
        test_robots_checker_fallback()

    # Chunker tests
    def test_chunker_splitting(self):
        test_chunker_basic_splitting()

    def test_chunker_overlap(self):
        test_chunker_overlap_presence()

    def test_chunker_empty(self):
        test_empty_text_chunking()

    # Retriever tests
    def test_retriever_embedding_output(self):
        test_embedding_engine_output()

    def test_retriever_faiss_persistence(self):
        test_faiss_vector_store_persistence()

    def test_retriever_semantic_query(self):
        test_semantic_retriever_query()

    def test_retriever_keyword_baseline(self):
        test_baseline_keyword_search()

    # Answer Guard tests
    def test_guard_refusal_empty(self):
        test_guard_refusal_on_empty_chunks()

    def test_guard_refusal_low_score(self):
        test_guard_refusal_on_low_confidence()

    def test_guard_allow_high_score(self):
        test_guard_allows_high_confidence()

    def test_guard_standard_refusal(self):
        test_standard_refusal_message()

    def test_guard_citation_validation(self):
        test_citation_validation()


if __name__ == "__main__":
    runner = unittest.TextTestRunner(verbosity=2)
    suite = unittest.TestLoader().loadTestsFromTestCase(CampusHelpAITestSuite)
    result = runner.run(suite)

    if result.wasSuccessful():
        print(f"\nALL {result.testsRun} TESTS PASSED SUCCESSFULLY! (100% Pass Rate)")
        sys.exit(0)
    else:
        print(f"\nTEST FAILURES DETECTED: {len(result.failures)} failures, {len(result.errors)} errors")
        sys.exit(1)

