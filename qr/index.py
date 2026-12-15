"""Pure-Python BM25 index over corpus chunks."""

import math
import re

from qr.types import Chunk

# BM25 Okapi parameters: k1 controls term-frequency saturation, b length normalisation.
K1 = 1.5
B = 0.75

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "again",
        "against",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with common English stopwords removed."""
    return [token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS]


class BM25Index:
    """An in-memory BM25 index over a sequence of chunks."""

    k1 = K1
    b = B

    def __init__(
        self,
        chunks: tuple[Chunk, ...] = (),
        tokenized: list[list[str]] | None = None,
        idf: dict[str, float] | None = None,
        avgdl: float = 0.0,
    ) -> None:
        self.chunks = tuple(chunks)
        self._tokenized = tokenized or []
        self._idf = idf or {}
        self._avgdl = avgdl

    @classmethod
    def build(cls, chunks) -> "BM25Index":
        """Build an index from an iterable of Chunk objects."""
        chunk_tuple = tuple(chunks)
        tokenized = [tokenize(chunk.text) for chunk in chunk_tuple]
        document_count = len(chunk_tuple)
        doc_freq: dict[str, int] = {}
        for tokens in tokenized:
            for term in set(tokens):
                doc_freq[term] = doc_freq.get(term, 0) + 1
        idf: dict[str, float] = {}
        for term, frequency in doc_freq.items():
            idf[term] = math.log(1.0 + (document_count - frequency + 0.5) / (frequency + 0.5))
        total_length = sum(len(tokens) for tokens in tokenized)
        avgdl = total_length / document_count if document_count else 0.0
        return cls(chunk_tuple, tokenized, idf, avgdl)

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, score) pairs ordered by descending BM25 score."""
        if k <= 0 or not self.chunks:
            return []
        query_terms = tokenize(query)
        if not query_terms:
            return []
        scores: list[tuple[float, int]] = []
        for index, tokens in enumerate(self._tokenized):
            if not tokens:
                continue
            length = len(tokens)
            frequencies: dict[str, int] = {}
            for term in tokens:
                frequencies[term] = frequencies.get(term, 0) + 1
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                idf = self._idf.get(term, 0.0)
                denominator = frequency + K1 * (
                    1.0 - B + B * (length / self._avgdl if self._avgdl else 1.0)
                )
                score += idf * (frequency * (K1 + 1.0) / denominator)
            if score > 0.0:
                scores.append((score, index))
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [(self.chunks[index], score) for score, index in scores[:k]]
