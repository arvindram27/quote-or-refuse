import pytest

from qr import config


@pytest.fixture
def envelope_tokens(monkeypatch):
    """Exercise the measured state without using a real provider."""
    tokens = 20
    monkeypatch.setattr(config, "ENVELOPE_TOKENS", tokens)
    return tokens
