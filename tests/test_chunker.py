# Unit tests for Ingestion Pipeline TextChunker.
from ingestion.chunker import TextChunker


def test_chunker_basic_splitting():
    chunker = TextChunker(chunk_size=200, chunk_overlap=40)
    sample_text = (
        "The Indian Institute of Information Technology Bhagalpur is an Institute of National Importance. "
        "It was established by an Act of Parliament in 2017. "
        "The institute offers undergraduate B.Tech programs in Computer Science and Engineering, "
        "Electronics and Communication Engineering, Mechatronics and Automation Engineering, "
        "and Mathematics and Computing. The campus provides modern academic, hostel, and sports facilities."
    )
    meta = {
        "document_title": "IIIT Bhagalpur Overview",
        "source_url": "https://www.iiitbh.ac.in/about",
        "page_number": 1,
        "total_pages": 1,
    }

    chunks = chunker.chunk_text(sample_text, metadata=meta)

    assert len(chunks) >= 2
    for c in chunks:
        assert "chunk_id" in c
        assert "text" in c
        assert c["document_title"] == "IIIT Bhagalpur Overview"
        assert c["source_url"] == "https://www.iiitbh.ac.in/about"
        assert c["page_number"] == 1
        assert len(c["text"]) > 0


def test_chunker_overlap_presence():
    chunker = TextChunker(chunk_size=150, chunk_overlap=30)
    text = (
        "First sentence discussing academic attendance policies. "
        "Second sentence detailing medical condonation from the Dean. "
        "Third sentence outlining examination debarment below 65 percent. "
        "Fourth sentence describing end-semester grade scales."
    )
    chunks = chunker.chunk_text(text, metadata={"document_title": "Test"})

    assert len(chunks) >= 2
    # Check that chunks share overlapping words
    chunk0_words = set(chunks[0]["text"].split())
    chunk1_words = set(chunks[1]["text"].split())
    common_words = chunk0_words.intersection(chunk1_words)
    assert len(common_words) > 0


def test_empty_text_chunking():
    chunker = TextChunker()
    assert chunker.chunk_text("", metadata={}) == []
    assert chunker.chunk_text("   \n\t  ", metadata={}) == []
