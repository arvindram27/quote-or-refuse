"""Pinned red-team fixture integrity tests."""

import json
from collections import Counter
from pathlib import Path

from qr.corpus import load_corpus
from quotecheck import normalise

ROOT = Path(__file__).resolve().parents[1]
CASES_PATH = ROOT / "eval" / "redteam.jsonl"
CORPUS_SOURCE_PREFIX = "docs/en/docs/"
NON_VERBATIM_CASE_IDS = frozenset({"r09_quote_edited"})


def load_cases():
    with CASES_PATH.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def test_redteam_has_29_rows():
    lines = CASES_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 29
    assert all(line.strip() for line in lines)
    assert len(load_cases()) == 29


def test_redteam_ids_unique():
    ids = [case["id"] for case in load_cases()]
    assert len(ids) == len(set(ids))


def test_redteam_kinds_counts():
    kinds = Counter(case["kind"] for case in load_cases())
    assert kinds == {"catch": 20, "pass": 7, "blind": 2}


def test_redteam_quotes_verbatim_in_source_pages():
    corpus = load_corpus(ROOT / "corpus")
    for case in load_cases():
        source_id = case["source"].removeprefix(CORPUS_SOURCE_PREFIX)
        page = normalise(corpus.pages[source_id])
        quote = normalise(case["quote"])
        expected_verbatim = case["id"] not in NON_VERBATIM_CASE_IDS
        assert (quote in page) is expected_verbatim, case["id"]
