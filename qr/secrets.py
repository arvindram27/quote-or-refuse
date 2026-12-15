"""Helpers for locating key-shaped strings in repository text."""

import hashlib
import re


def secret_lines(data):
    # Assemble the prefixes so this tracked scanner does not match its own source.
    prefixes = (b"fw" + b"_", b"sk" + b"-or-", b"sk" + b"-")
    hex_run = re.compile(rb"(?<![a-fA-F0-9])[a-fA-F0-9]{40}(?![a-fA-F0-9])")
    key_assignment = re.compile(rb"\b[A-Za-z0-9_]+_API_KEY[ \t]*=[ \t]*(.*)")
    for number, line in enumerate(data.splitlines(), 1):
        values = (match.group(1).strip() for match in key_assignment.finditer(line))
        has_value = any(
            value and not value.startswith(b"#")
            and not re.fullmatch(rb"""(?:""|'')\s*(?:#.*)?""", value)
            for value in values
        )
        if any(prefix in line for prefix in prefixes) or hex_run.search(line) or has_value:
            yield number, hashlib.sha256(line).hexdigest()
