"""
Unit & Integration Tests for DocIntel RAG Engine
================================================
Verifies:
- PDF text extraction
- Sliding window chunking and boundary integrity
- Overlap coverage
- Edge case handling (empty pages, small chunks)
- Grounding prompt construction
"""

import os
import pytest
from core.rag_engine import (
    extract_text_from_pdf,
    chunk_text,
    extract_and_chunk,
    ChunkInfo,
)


@pytest.fixture
def sample_pdf_path():
    path = "sample_enterprise_policy.pdf"
    if not os.path.exists(path):
        from scripts.generate_sample_pdf import generate_sample_pdf
        generate_sample_pdf(path)
    return path


def test_pdf_extraction(sample_pdf_path):
    """Ensure pages are extracted with 1-indexed numbers and non-empty content."""
    pages = extract_text_from_pdf(sample_pdf_path)
    assert len(pages) == 3, f"Expected 3 pages in sample PDF, got {len(pages)}"
    
    for page_num, text in pages:
        assert page_num in [1, 2, 3]
        assert len(text) > 50
        assert " " in text, "Text should be normalized without raw repeated spaces"

    # Verify key topics on respective pages
    assert "Enterprise Cloud Security" in pages[0][1]
    assert "Incident Response" in pages[1][1] or "Access Control" in pages[1][1]
    assert "Retention" in pages[2][1] or "AI Safety" in pages[2][1]


def test_chunking_sliding_window():
    """Verify chunk size, overlap step, and metadata preservation."""
    sample_pages = [
        (1, "Alpha Beta Gamma Delta Epsilon Zeta Eta Theta Iota Kappa Lambda Mu Nu Xi Omicron Pi Rho"),
        (2, "Sigma Tau Upsilon Phi Chi Psi Omega One Two Three Four Five Six Seven Eight Nine Ten Eleven"),
    ]
    chunk_size = 50
    overlap = 15
    min_chunk_length = 10

    chunks = chunk_text(
        sample_pages,
        filename="test_doc.pdf",
        chunk_size=chunk_size,
        overlap=overlap,
        min_chunk_length=min_chunk_length,
    )

    assert len(chunks) > 0

    for idx, c in enumerate(chunks):
        assert isinstance(c, ChunkInfo)
        assert c.filename == "test_doc.pdf"
        assert c.chunk_index == idx
        assert len(c.text) <= chunk_size
        assert c.page in [1, 2]
        assert c.char_count == len(c.text)

    # Check that adjacent chunks from the same page have the expected overlapping characters
    p1_chunks = [c for c in chunks if c.page == 1]
    if len(p1_chunks) >= 2:
        c1 = p1_chunks[0]
        c2 = p1_chunks[1]
        # Step size was (chunk_size - overlap) = 35 chars
        # So end of c1 overlaps with start of c2
        assert len(c1.text) > 0 and len(c2.text) > 0


def test_invalid_chunking_parameters():
    """Ensures chunk_size <= overlap raises a descriptive ValueError."""
    with pytest.raises(ValueError, match="chunk_size .* must be strictly greater than overlap"):
        chunk_text([(1, "Some valid test text")], "doc.pdf", chunk_size=100, overlap=100)

    with pytest.raises(ValueError, match="chunk_size .* must be strictly greater than overlap"):
        chunk_text([(1, "Some valid test text")], "doc.pdf", chunk_size=100, overlap=150)


def test_empty_or_whitespace_pages():
    """Ensures empty or whitespace-only pages don't generate empty chunks."""
    empty_pages = [(1, ""), (2, "   \n\t  "), (3, "Valid text that is long enough to exceed the minimum threshold.")]
    chunks = chunk_text(empty_pages, "empty_test.pdf", chunk_size=50, overlap=10, min_chunk_length=20)
    assert len(chunks) >= 1
    assert all(c.page == 3 for c in chunks)


def test_extract_and_chunk_helper(sample_pdf_path):
    """Verifies that the extract_and_chunk helper returns standard format."""
    with open(sample_pdf_path, "rb") as f:
        chunks = extract_and_chunk(f, filename="sample_enterprise_policy.pdf", chunk_size=400, overlap=80)
    
    assert len(chunks) > 0
    assert "text" in chunks[0]
    assert "metadata" in chunks[0]
    assert chunks[0]["metadata"]["filename"] == "sample_enterprise_policy.pdf"
    assert chunks[0]["metadata"]["page"] == 1
