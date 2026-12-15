"""Normalisation and stemming tests for quotecheck."""

from quotecheck import normalise, stem
from quotecheck.core import numbers


def test_curly_quotes_to_straight():
    assert normalise("\u2018alpha\u2019 \u201cbeta\u201d") == "'alpha' \"beta\""


def test_dashes_normalised():
    dashed = "a\u2010b\u2011c\u2012d\u2013e\u2014f\u2015g\u2212h"
    assert normalise(dashed) == "a-b-c-d-e-f-g-h"


def test_whitespace_collapsed():
    assert normalise("  alpha\tbeta\n gamma\u00a0\u200b delta  ") == "alpha beta gamma delta"


def test_backticks_and_emphasis_removed():
    assert normalise("`code` **bold** __strong__ *em* _it_") == "code bold strong em it"


def test_markdown_link_reduced_to_text():
    text = "See [the **guide**](https://example.test/a_b) and ![logo](img.png)."
    assert normalise(text) == "See the guide and logo."


def test_numbers_with_thousands():
    assert numbers("Totals: 1,234 and 12,345.67.") == {"1234", "12345.67"}


def test_nfkc_for_ligatures_and_width():
    assert normalise("\ufb01le \uff11\uff12\uff13 \uff21\uff22\uff23") == "file 123 ABC"


def test_stemming_plural():
    assert stem("queries") == "query"
    assert stem("responses") == stem("response")


def test_stemming_ed():
    assert stem("passed") == "pass"
    assert stem("declared") == stem("declare")


def test_stemming_ing():
    assert stem("loading") == "load"
    assert stem("indicating") == stem("indicates")


def test_stemming_guards():
    assert stem("pass") == "pass"
    assert stem("focus") == "focus"
    assert stem("analysis") == "analysis"


def test_stemming_pairs():
    pairs = [
        ("required", "requires"),
        ("declared", "declare"),
        ("created", "create"),
        ("based", "base"),
        ("used", "use"),
    ]
    for left, right in pairs:
        assert stem(left) == stem(right), (left, right)
