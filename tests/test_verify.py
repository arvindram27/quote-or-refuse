"""Deterministic verifier behaviour tests."""

from pathlib import Path

from qr.corpus import load_corpus
from quotecheck import Claim, Verdict, normalise, verify
from quotecheck.core import CONNECTIVES, STOP

PAGE_ID = "tutorial/page.md"
BASE_QUOTE = "To return HTTP responses with errors to the client you use `HTTPException`."
BASE_SENTENCE = "To return HTTP responses with errors to the client you use HTTPException."
STATUS_QUOTE = '`200` is the default status code, which means everything was "OK".'
NEGATED_QUOTE = (
    "This response is used when there is no content to return to the client, "
    "and so the response must not have a body."
)


def run_verify(
    sentence,
    quote=BASE_QUOTE,
    *,
    pages=None,
    allowed=None,
    source_id=PAGE_ID,
):
    if pages is None:
        pages = {PAGE_ID: normalise(f"Context before. {quote} Context after.")}
    if allowed is None:
        allowed = frozenset(pages)
    return verify(Claim(sentence=sentence, quote=quote, source_id=source_id), pages, allowed)


def test_exact_span_passes():
    assert run_verify(BASE_SENTENCE) == Verdict(True, (), ())


def test_a4_link_line_copied_verbatim_from_pinned_corpus_passes():
    source = "advanced/response-directly.md"
    root = Path(__file__).resolve().parents[1] / "corpus"
    corpus = load_corpus(root)
    quote = next(
        line
        for line in corpus.raw_pages[source].splitlines()
        if line.startswith("If you declare a [Response Model]")
    )
    assert quote in corpus.pages[source]
    assert run_verify(
        normalise(quote), quote, pages={source: corpus.pages[source]}, source_id=source
    ) == Verdict(True, (), ())


def test_one_word_change_fails():
    sentence = "To return HTTP responses with faults to the client you use HTTPException."
    verdict = run_verify(sentence)
    assert not verdict.ok
    assert verdict.reasons == ("missing_content",)
    assert verdict.missing == ("faults",)


def test_unretrieved_page_fails():
    verdict = run_verify(BASE_SENTENCE, allowed=frozenset({"other.md"}))
    assert verdict == Verdict(False, ("source_not_in_candidates",), ())


def test_unknown_source_fails():
    verdict = run_verify(BASE_SENTENCE, source_id="unknown.md")
    assert verdict == Verdict(False, ("source_not_in_candidates",), ())


def test_short_quote_fails():
    quote = "You almost never use them directly."
    verdict = run_verify(quote, quote)
    assert verdict == Verdict(False, ("quote_too_short",), ())


def test_thin_sentence_fails():
    verdict = run_verify("To return HTTP.")
    assert verdict == Verdict(False, ("sentence_too_thin",), ())


def test_unrelated_quote_fails_on_containment():
    verdict = run_verify("The server sends the response to the client.")
    assert not verdict.ok
    assert verdict.reasons == ("missing_content",)


def test_near_extractive_sentence_passes_on_containment():
    sentence = "To return HTTP responses with errors to the client you used HTTPException."
    assert run_verify(sentence) == Verdict(True, (), ())


def test_number_mismatch_fails():
    verdict = run_verify("The default status code is 201.", STATUS_QUOTE)
    assert not verdict.ok
    assert verdict.reasons == ("missing_content", "number_not_in_quote")
    assert verdict.missing == ("201",)


def test_number_present_passes():
    verdict = run_verify("200 is the default status code for OK.", STATUS_QUOTE)
    assert verdict == Verdict(True, (), ())


def test_negation_flip_fails():
    sentence = "This response is used when there is content to return to the client."
    verdict = run_verify(sentence, NEGATED_QUOTE)
    assert verdict == Verdict(False, ("negation_mismatch",), ())


def test_negation_in_both_passes():
    quote = "This response is used when there is no content to return to the client."
    assert run_verify(quote, quote) == Verdict(True, (), ())


def test_a2_sentence_contained_in_longer_quote_passes_despite_later_negations():
    source = "tutorial/path-params-numeric-validations.md"
    root = Path(__file__).resolve().parents[1] / "corpus"
    corpus = load_corpus(root)
    quote = (
        "A path parameter is always required because it has to be part of the URL path. "
        "Adding None to its type does not make it optional. A parameter declared with Path "
        "cannot have a default value."
    )
    assert quote in corpus.pages[source]
    verdict = verify(
        Claim(
            sentence="A path parameter is always required because it has to be part of the URL path.",
            quote=quote,
            source_id=source,
        ),
        {source: corpus.pages[source]},
        frozenset({source}),
    )
    assert verdict == Verdict(True, (), ())


def test_multiple_reasons_reported():
    verdict = run_verify("The default status code is 201.", STATUS_QUOTE)
    assert verdict.reasons == ("missing_content", "number_not_in_quote")
    assert len(verdict.reasons) == 2


def test_verdict_deterministic():
    first = run_verify(BASE_SENTENCE)
    second = run_verify(BASE_SENTENCE)
    third = run_verify(BASE_SENTENCE)
    assert first == second == third


def test_modal_may_for_must_fails():
    sentence = (
        "This response is used when there is no content to return to the client "
        "and so the response may not have a body."
    )
    verdict = run_verify(sentence, NEGATED_QUOTE)
    assert not verdict.ok
    assert verdict.reasons == ("missing_content",)
    assert verdict.missing == ("may",)


def test_preposition_to_for_from_fails():
    quote = "The status codes in the 400 range mean that there was an error from the client."
    sentence = "The status codes in the 400 range mean that there was an error to the client."
    verdict = run_verify(sentence, quote)
    assert not verdict.ok
    assert verdict.reasons == ("missing_content",)
    assert verdict.missing == ("to",)


def test_connective_because_for_and_fails():
    sentence = (
        "This response is used when there is no content to return to the client "
        "because the response must not have a body."
    )
    verdict = run_verify(sentence, NEGATED_QUOTE)
    assert not verdict.ok
    assert verdict.reasons == ("missing_content",)
    assert verdict.missing == ("because",)


def test_connective_then_for_and_fails():
    sentence = (
        "This response is used when there is no content to return to the client, "
        "then the response must not have a body."
    )
    verdict = run_verify(sentence, NEGATED_QUOTE)
    assert not verdict.ok
    assert verdict.reasons == ("missing_content",)
    assert verdict.missing == ("then",)


def test_allowlisted_connective_passes():
    for connective in ("Also", "Here", "Note"):
        verdict = run_verify(f"{connective}, {BASE_SENTENCE}")
        assert verdict == Verdict(True, (), ())


def test_reordered_sentence_passes_when_quote_supports_the_words():
    sentence = "You use HTTPException to return HTTP responses with errors to the client."
    assert run_verify(sentence) == Verdict(True, (), ())


def test_order_runs_over_present_words_only():
    verdict = run_verify("The server sends the response to the client.")
    assert "missing_content" in verdict.reasons
    assert "word_order" not in verdict.reasons


def test_missing_content_fails():
    quote = "A request body is data sent by the client to your API."
    sentence = "A request body is encrypted data sent by the client to your API."
    verdict = run_verify(sentence, quote)
    assert not verdict.ok
    assert "missing_content" in verdict.reasons
    assert verdict.missing == ("encrypted",)


def test_missing_words_reported():
    verdict = run_verify("The server sends the response to the client.")
    assert verdict.missing == ("sends", "server")


def test_connectives_list_is_exactly_three_words():
    assert CONNECTIVES == frozenset({"also", "here", "note"})
    assert len(CONNECTIVES) == 3


def test_stop_list_holds_no_modals():
    modals = frozenset({"can", "could", "may", "might", "must", "should", "will", "would"})
    assert STOP.isdisjoint(modals)
