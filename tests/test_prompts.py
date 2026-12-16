import json

from qr.pipeline import _claim
from qr.prompts import DRAFT_PROMPT, REPAIR_PROMPT


def test_prompt_pins_the_chunk_and_order_rules():
    assert (
        "Several claims may quote the same chunk. "
        "Use distinct chunks only when the question asks for a distinct chunk per claim. "
        "Never refuse because of how many chunks there are. "
        "Keep the sentence inside the words of its quote."
    ) in DRAFT_PROMPT


def test_draft_requires_each_claim_to_stay_with_its_own_quote():
    assert "Each sentence restates only its own quote" in DRAFT_PROMPT
    assert 'comparison, or a statement like "this sets X"' in DRAFT_PROMPT
    assert "widen the quote to a longer" in DRAFT_PROMPT
    assert "Drop the sentence only when no span on the page supports it." in DRAFT_PROMPT
    assert "An empty claims array is the wrong answer when the page supports one." in DRAFT_PROMPT


def test_repair_includes_a_complete_schema_valid_example():
    assert 'The input fields "sentence", "quote", and "source" are the claim' in REPAIR_PROMPT
    assert "A payload missing any field is rejected." in REPAIR_PROMPT
    assert "Keep the input quote" in REPAIR_PROMPT
    sample = json.loads(REPAIR_PROMPT[REPAIR_PROMPT.index('{"sentence":') :])
    assert set(sample) == {"sentence", "quote", "source"}
    assert _claim(sample).source_id == sample["source"]
