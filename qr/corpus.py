"""Load markdown pages, normalise their text, and split them into chunks."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from qr.types import Chunk, Corpus

CHUNK_TARGET = 800
CHUNK_OVERLAP = 120

_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_SINGLE_QUOTES = "\u2018\u2019\u201a\u201b\u2032"
_DOUBLE_QUOTES = "\u201c\u201d\u201e\u201f\u2033"
_FENCE_OPEN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$")
_TITLE_LINE = re.compile(r"^title[ \t]*:[ \t]*(.+?)[ \t]*$", re.MULTILINE)
_SENTENCE_BREAK = re.compile(r"[.!?][\"')\]]*[ \t\r\n]+(?=[A-Z0-9\"'(])")


class CorpusEmpty(Exception):
    """Raised when a corpus directory yields no readable markdown pages."""


@dataclass
class _Unit:
    text: str
    raw_start: int
    raw_end: int


@dataclass
class _Paragraph:
    raw_start: int
    raw_end: int
    text: str


def normalise_text(text: str) -> str:
    """Normalise text for indexing while preserving words and punctuation."""
    text = unicodedata.normalize("NFKC", text)
    for char in _DASHES:
        text = text.replace(char, "-")
    for char in _SINGLE_QUOTES:
        text = text.replace(char, "'")
    for char in _DOUBLE_QUOTES:
        text = text.replace(char, '"')
    # Remove inline markdown markers (emphasis and backticks).
    text = text.replace("*", "").replace("_", "").replace("`", "")
    # Strip ATX heading markers before collapsing whitespace.
    text = re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _frontmatter(raw: str) -> tuple[int, str | None]:
    """Return the offset where page content begins and an optional title."""
    lines = raw.splitlines(keepends=True)
    if not lines:
        return 0, None
    first = lines[0].lstrip("\ufeff").strip()
    if first != "---":
        return 0, None
    end_index = None
    for index in range(1, len(lines)):
        if lines[index].strip() in ("---", "..."):
            end_index = index
            break
    if end_index is None:
        return 0, None
    front = "".join(lines[1:end_index])
    title = None
    match = _TITLE_LINE.search(front)
    if match:
        title = match.group(1).strip().strip("\"'").strip()
    content_start = sum(len(line) for line in lines[: end_index + 1])
    return content_start, title or None


def _trim_span(raw: str, start: int, end: int) -> tuple[int, int]:
    while start < end and raw[start].isspace():
        start += 1
    while end > start and raw[end - 1].isspace():
        end -= 1
    return start, end


def _parse_paragraphs(raw: str, content_start: int) -> list[_Paragraph]:
    paragraphs: list[_Paragraph] = []
    fence_char: str | None = None
    fence_len = 0
    p_start: int | None = None
    p_end: int | None = None

    def flush() -> None:
        nonlocal p_start, p_end
        if p_start is None or p_end is None:
            p_start = p_end = None
            return
        start, end = _trim_span(raw, p_start, p_end)
        p_start = p_end = None
        if start >= end:
            return
        normalised = normalise_text(raw[start:end])
        if normalised:
            paragraphs.append(_Paragraph(start, end, normalised))

    pos = content_start
    for line in raw[content_start:].splitlines(keepends=True):
        line_start = pos
        pos += len(line)
        stripped = line.strip()
        if fence_char is not None:
            if re.match(rf"^[ \t]{{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                fence_char = None
                fence_len = 0
            continue
        fence = _FENCE_OPEN.match(line)
        if fence:
            flush()
            marker = fence.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            continue
        if not stripped:
            flush()
            continue
        if p_start is None:
            p_start = line_start
        p_end = line_start + len(line.rstrip("\r\n"))
    flush()
    return paragraphs


def _sentence_spans(raw_slice: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BREAK.finditer(raw_slice):
        end = match.end()
        spans.append((start, end))
        start = end
    if start < len(raw_slice):
        spans.append((start, len(raw_slice)))
    return spans


def _units(raw: str, paragraphs: list[_Paragraph]) -> list[_Unit]:
    units: list[_Unit] = []
    for paragraph in paragraphs:
        if len(paragraph.text) <= CHUNK_TARGET:
            units.append(_Unit(paragraph.text, paragraph.raw_start, paragraph.raw_end))
            continue
        raw_slice = raw[paragraph.raw_start : paragraph.raw_end]
        for start, end in _sentence_spans(raw_slice):
            s_start, s_end = _trim_span(raw_slice, start, end)
            if s_start >= s_end:
                continue
            text = normalise_text(raw_slice[s_start:s_end])
            if text:
                units.append(
                    _Unit(
                        text,
                        paragraph.raw_start + s_start,
                        paragraph.raw_start + s_end,
                    )
                )
    return units


def _page_title(page_path: str, frontmatter_title: str | None, raw: str, content_start: int) -> str:
    if frontmatter_title:
        return normalise_text(frontmatter_title)
    fence_char: str | None = None
    fence_len = 0
    for line in raw[content_start:].splitlines():
        if fence_char is not None:
            if re.match(rf"^[ \t]{{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                fence_char = None
                fence_len = 0
            continue
        fence = _FENCE_OPEN.match(line)
        if fence:
            marker = fence.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            continue
        match = _HEADING.match(line)
        if match:
            title = normalise_text(match.group(1))
            if title:
                return title
    return Path(page_path).stem


def _process_page(page_path: str, text: str) -> tuple[str, str, list[Chunk]]:
    content_start, frontmatter_title = _frontmatter(text)
    title = _page_title(page_path, frontmatter_title, text, content_start)
    paragraphs = _parse_paragraphs(text, content_start)
    units = _units(text, paragraphs)
    if not units:
        return title, "", []

    norm_starts: list[int] = []
    position = 0
    for unit in units:
        norm_starts.append(position)
        position += len(unit.text) + 1
    page_text = " ".join(unit.text for unit in units)

    # Greedy packing on unit boundaries with character overlap between chunks.
    spans: list[tuple[int, int]] = []
    chunk_start = 0
    current_end = 0
    current_len = 0
    has_new_unit = False
    for index, unit in enumerate(units):
        unit_start = norm_starts[index]
        unit_end = unit_start + len(unit.text)
        separator = 1 if current_len > 0 else 0
        if has_new_unit and current_len + separator + len(unit.text) > CHUNK_TARGET:
            spans.append((chunk_start, current_end))
            previous_len = current_end - chunk_start
            if previous_len > CHUNK_OVERLAP:
                chunk_start = current_end - CHUNK_OVERLAP
            else:
                chunk_start = current_end
            current_len = current_end - chunk_start
            has_new_unit = False
            separator = 1 if current_len > 0 else 0
        current_len += separator + len(unit.text)
        current_end = unit_end
        has_new_unit = True
    if has_new_unit:
        spans.append((chunk_start, current_end))

    def raw_offset_for(norm_offset: int, raw_end: int) -> int:
        for index, unit in enumerate(units):
            unit_norm_start = norm_starts[index]
            unit_norm_end = unit_norm_start + len(unit.text)
            if norm_offset < unit_norm_end:
                if norm_offset <= unit_norm_start:
                    return unit.raw_start
                offset = unit.raw_start + (norm_offset - unit_norm_start)
                return min(offset, unit.raw_end - 1, max(unit.raw_start, raw_end - 1))
        return raw_end - 1

    chunks: list[Chunk] = []
    used_offsets: set[int] = set()
    for start, end in spans:
        chunk_text = page_text[start:end].strip()
        if not chunk_text:
            continue
        last_index = max(index for index, unit_start in enumerate(norm_starts) if unit_start < end)
        raw_end = units[last_index].raw_end
        raw_start = raw_offset_for(start, raw_end)
        while raw_start in used_offsets and raw_start < raw_end - 1:
            raw_start += 1
        used_offsets.add(raw_start)
        chunk_id = hashlib.sha1(f"{page_path}:{raw_start}".encode()).hexdigest()[:16]
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                page_path=page_path,
                page_title=title,
                text=chunk_text,
                raw=text[raw_start:raw_end],
            )
        )
    return title, page_text, chunks


def chunk_page(page_path: str, text: str) -> list[Chunk]:
    """Split one raw markdown page into overlapping chunks."""
    return _process_page(page_path, text)[2]


def load_corpus(root: Path) -> Corpus:
    """Load every markdown page under root and build its chunk tuple."""
    root = Path(root)
    files: list[Path] = []
    if root.is_dir():
        files = sorted(
            (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() == ".md"),
            key=lambda path: path.relative_to(root).as_posix(),
        )
    pages: dict[str, str] = {}
    raw_pages: dict[str, str] = {}
    chunks: list[Chunk] = []
    for file in files:
        page_path = file.relative_to(root).as_posix()
        raw = file.read_text(encoding="utf-8")
        _title, page_text, page_chunks = _process_page(page_path, raw)
        if not page_text:
            continue
        pages[page_path] = page_text
        raw_pages[page_path] = raw
        chunks.extend(page_chunks)
    if not pages:
        raise CorpusEmpty(f"No markdown pages loaded from {root}")
    return Corpus(pages=pages, raw_pages=raw_pages, chunks=tuple(chunks))
