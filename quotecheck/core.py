# quotecheck/core.py
import re
import unicodedata

_DASH = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
_QUOTE = {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"',
          0x00A0: " ", 0x200B: ""}
_WS = re.compile(r"\s+")
_MD = [
    (re.compile(r"`+"), ""),
    (re.compile(r"\*\*|__|\*|_"), ""),
    (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"),
]
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_TOKEN = re.compile(r"[a-z0-9']+")

NEGATIONS = frozenset(
    "not no never cannot can't won't don't doesn't isn't aren't "
    "without none neither nor deprecated".split()
)
STOP = frozenset(
    "a an the of in on at for by as is are was were be been being "
    "it its this that these those if than such which who whom whose "
    "what when where how do does did done shall you your we our they "
    "their he she his her i me my".split()
)
CONNECTIVES = frozenset("also here note".split())

MIN_QUOTE_TOKENS = 8
MIN_CONTENT_TOKENS = 4


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = t.translate(_DASH).translate(_QUOTE)
    for pattern, repl in _MD:
        t = pattern.sub(repl, t)
    return _WS.sub(" ", t).strip()


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def stem(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    if len(t) >= 4 and t.endswith("ed"):
        t = t[:-1]
    elif len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    return t


def content_stems(text: str) -> list[str]:
    return [stem(t) for t in tokens(text) if t not in STOP]


def numbers(text: str) -> set[str]:
    return {m.group(0).replace(",", "") for m in _NUM.finditer(text)}


from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    sentence: str
    quote: str
    source_id: str


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reasons: tuple[str, ...]
    missing: tuple[str, ...] = ()


def verify(claim: Claim, pages: dict[str, str],
           allowed: frozenset[str]) -> Verdict:
    """pages: source_id -> normalised page. allowed: retrieved ids."""
    if claim.source_id not in allowed or claim.source_id not in pages:
        return Verdict(False, ("source_not_in_candidates",))

    page = pages[claim.source_id]
    quote = normalise(claim.quote)
    sentence = normalise(claim.sentence)
    reasons: list[str] = []

    if quote not in page:
        reasons.append("quote_not_verbatim")

    q_tokens = tokens(quote)
    q_stems = [stem(t) for t in q_tokens]
    q_set = set(q_stems)
    s_words = [t for t in tokens(sentence) if t not in STOP]

    if len(q_tokens) < MIN_QUOTE_TOKENS:
        reasons.append("quote_too_short")
    if len(s_words) < MIN_CONTENT_TOKENS:
        reasons.append("sentence_too_thin")

    missing = sorted(
        {t for t in s_words if stem(t) not in q_set and t not in CONNECTIVES}
    )
    if missing:
        reasons.append("missing_content")

    present = [
        stem(t) for t in s_words
        if stem(t) in q_set and t not in CONNECTIVES
    ]
    i = 0
    for t in q_stems:
        if i < len(present) and t == present[i]:
            i += 1
    if i < len(present):
        reasons.append("word_order")

    if not numbers(sentence) <= numbers(quote):
        reasons.append("number_not_in_quote")

    s_neg = any(t in NEGATIONS for t in tokens(sentence))
    q_neg = any(t in NEGATIONS for t in q_tokens)
    if s_neg != q_neg:
        reasons.append("negation_mismatch")

    return Verdict(not reasons, tuple(reasons), tuple(missing))
