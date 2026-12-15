"""Corpus loader, normalisation, and chunking tests."""

import hashlib
from pathlib import Path

import pytest

from qr.corpus import CHUNK_OVERLAP, CorpusEmpty, chunk_page, load_corpus

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/tiny_corpus"
BOUNDARY_SENTENCE = "The harbor master seals the ledger before the evening ferry departs."
FENCED_SENTINEL = "FENCED_CODE_SENTINEL"


def test_empty_dir_raises_corpus_empty(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(CorpusEmpty):
        load_corpus(empty)


def test_chunk_ids_are_stable():
    first = load_corpus(FIXTURE)
    second = load_corpus(FIXTURE)
    assert first.chunks
    assert [chunk.chunk_id for chunk in first.chunks] == [chunk.chunk_id for chunk in second.chunks]
    assert len({chunk.chunk_id for chunk in first.chunks}) == len(first.chunks)
    for chunk in first.chunks:
        assert len(chunk.chunk_id) == 16
        int(chunk.chunk_id, 16)
        raw_page = first.raw_pages[chunk.page_path]
        assert chunk.raw in raw_page
        if raw_page.count(chunk.raw) == 1:
            offset = raw_page.find(chunk.raw)
            expected = hashlib.sha1(f"{chunk.page_path}:{offset}".encode()).hexdigest()[:16]
            assert chunk.chunk_id == expected
    text = "First paragraph.\n\nSecond paragraph."
    assert chunk_page("demo.md", text) == chunk_page("demo.md", text)


def test_chunk_overlap_keeps_boundary_sentence():
    corpus = load_corpus(FIXTURE)
    page_path = "05_boundary.md"
    chunks = [chunk for chunk in corpus.chunks if chunk.page_path == page_path]
    assert len(chunks) >= 2
    containing = [chunk for chunk in chunks if BOUNDARY_SENTENCE in chunk.text]
    assert len(containing) >= 2
    assert any(
        BOUNDARY_SENTENCE in chunks[index].text and BOUNDARY_SENTENCE in chunks[index + 1].text
        for index in range(len(chunks) - 1)
    )
    overlap = chunks[0].text[-CHUNK_OVERLAP:]
    assert overlap in chunks[1].text
    for chunk in containing:
        assert chunk.text in corpus.pages[page_path]
        assert chunk.raw in corpus.raw_pages[page_path]


def test_frontmatter_and_fences_removed_from_index_text():
    corpus = load_corpus(FIXTURE)
    assert len(corpus.pages) == 5
    page_path = "04_code_and_quotes.md"
    page_text = corpus.pages[page_path]
    raw_page = corpus.raw_pages[page_path]
    assert "title:" not in page_text
    assert "source:" not in page_text
    assert FENCED_SENTINEL not in page_text
    assert FENCED_SENTINEL in raw_page
    assert "```" not in page_text
    for chunk in corpus.chunks:
        assert "title:" not in chunk.text
        assert FENCED_SENTINEL not in chunk.text
        assert "`" not in chunk.text
        assert "**" not in chunk.text
        assert "\u201c" not in chunk.text
        assert "\u2014" not in chunk.text
    assert "generator-old but reliable-runs until midnight" in page_text
    assert "Use the ledger binder and always check the backup lamp." in page_text
    titles = {chunk.page_path: chunk.page_title for chunk in corpus.chunks}
    assert titles["04_code_and_quotes.md"] == "Field Station Notes"
    assert titles["03_cedar.md"] == "Cedar Survey"


def test_load_counts_match_snapshot():
    corpus = load_corpus(ROOT / "corpus")
    assert len(corpus.pages) == 159
    assert 900 <= len(corpus.chunks) <= 2400
    assert len({chunk.chunk_id for chunk in corpus.chunks}) == len(corpus.chunks)
