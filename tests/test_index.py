"""BM25 index tests against the tiny fixture corpus."""

import time
from pathlib import Path

from qr.corpus import load_corpus
from qr.index import BM25Index

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/tiny_corpus"


def test_bm25_ranks_known_phrase_first():
    corpus = load_corpus(FIXTURE)
    index = BM25Index.build(corpus.chunks)
    results = index.search("tidal locking keeps one face toward earth")
    assert results
    top_chunk, top_score = results[0]
    assert top_chunk.page_path == "01_tides.md"
    assert top_score > 0
    assert len(results) <= 4
    second = index.search("waggle dance nectar distance")
    assert second[0][0].page_path == "02_bees.md"
    limited = index.search("the harbor ledger vessel", k=1)
    assert len(limited) == 1
    assert limited[0][0].page_path == "05_boundary.md"


def test_query_with_only_stopwords_returns_empty():
    corpus = load_corpus(FIXTURE)
    index = BM25Index.build(corpus.chunks)
    assert index.search("the and of to in a") == []
    assert index.search("") == []


def test_index_builds_under_two_seconds():
    corpus = load_corpus(FIXTURE)
    started = time.perf_counter()
    index = BM25Index.build(corpus.chunks)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0
    assert index.search("tidal", k=1)
