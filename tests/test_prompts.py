from qr.prompts import DRAFT_PROMPT


def test_prompt_pins_the_chunk_and_order_rules():
    assert (
        "Several claims may quote the same chunk. "
        "Use distinct chunks only when the question asks for a distinct chunk per claim. "
        "Never refuse because of how many chunks there are. "
        "Keep the sentence inside the words and the order of its quote."
    ) in DRAFT_PROMPT
