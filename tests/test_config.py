"""Derived configuration coherence tests."""

import ast
from pathlib import Path

from qr.latency import config_text

ROOT = Path(__file__).resolve().parents[1]


def check_config_text(text, source=None):
    lines = text.splitlines()
    values = {}
    expected = {"LOW_MS", "HIGH_MS", "DEFAULT_MS", "DRAFT_MAX_TOKENS"}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
            if name in expected:
                assert name not in values
                values[name] = ast.literal_eval(node.value)
                assert type(values[name]) is int
                comment = lines[node.end_lineno - 1].partition("# Source: ")[2]
                assert comment.endswith(".json")
                if source is not None:
                    assert comment == source.as_posix()
    assert values.keys() == expected
    assert values["LOW_MS"] < values["DEFAULT_MS"] <= values["HIGH_MS"]
    assert 180 <= values["DRAFT_MAX_TOKENS"] <= 400


def test_config_defaults_coherent():
    source = Path("docs/latency_baseline.json")
    check_config_text(config_text(900, 2400, 1500, 260, source), source)
    if (ROOT / "qr/config.py").is_file():
        check_config_text((ROOT / "qr/config.py").read_text(encoding="utf-8"))
