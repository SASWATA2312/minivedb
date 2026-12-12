from pathlib import Path

import pytest

pytest.importorskip("pypdf")

from minivedb.pdf_loader import load_pdf


SAMPLE = Path(__file__).resolve().parents[1] / "data" / "overfitting_underfitting_bias_variance.pdf"


def test_pdf_chunks_have_overlap_and_sources():
    chunks = load_pdf(SAMPLE, words_per_chunk=40, overlap_words=5)
    assert chunks[0]["source"] == SAMPLE.name
    assert "\n" in chunks[0]["text"]
    assert chunks[0]["page"] == chunks[1]["page"] == 1
    assert chunks[0]["text"].split()[-5:] == chunks[1]["text"].split()[:5]
    assert all(len(chunk["text"].split()) <= 40 for chunk in chunks)


def test_pdf_rejects_invalid_overlap():
    with pytest.raises(ValueError, match="overlap_words"):
        load_pdf(SAMPLE, words_per_chunk=40, overlap_words=40)



def test_invalid_pdf_has_readable_error(tmp_path):
    path = tmp_path / "invalid.pdf"
    path.write_bytes(b"not a PDF")
    with pytest.raises(ValueError, match="Could not read PDF"):
        load_pdf(path)
