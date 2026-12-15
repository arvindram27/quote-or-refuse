"""Errors crossing the provider boundary."""

from typing import Literal

ErrorCode = Literal["auth", "not_found", "rate_limit", "timeout", "server", "bad_json"]


class ProviderError(Exception):
    def __init__(self, code: ErrorCode, status: int | None = None):
        super().__init__(code)
        self.code = code
        self.status = status
