"""Core data types for the quote-or-refuse corpus layer."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """One retrievable slice of a page with normalised and original text."""

    chunk_id: str
    page_path: str
    page_title: str
    text: str
    raw: str


@dataclass(frozen=True)
class Corpus:
    """Loaded corpus: normalised pages, original pages, and indexed chunks."""

    pages: dict[str, str]
    raw_pages: dict[str, str]
    chunks: tuple[Chunk, ...]
