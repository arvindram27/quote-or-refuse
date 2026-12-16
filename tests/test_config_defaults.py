"""The stops are recomputed from the samples they came from. A hand-edited stop fails here."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qr import budget as qb
from qr import config, derive_stops


def _doc():
    return json.loads(Path(config.MEASURED_FILE).read_text(encoding="utf-8"))


def test_draft_p95_matches_the_samples():
    assert config.DRAFT_P95_MS == derive_stops.p95_nearest_rank(_doc()["samples_ms"])


def test_stops_match_the_samples():
    st = derive_stops.stops(config.DRAFT_P95_MS)
    assert config.LOW_MS == st["LOW_MS"]
    assert config.DEFAULT_MS == st["DEFAULT_MS"]
    assert config.HIGH_MS == st["HIGH_MS"]


def test_refit_and_rmse_margin_are_pinned():
    assert config.DRAFT_LATENCY_MS_PER_TOKEN == pytest.approx(3.38479697)
    assert config.DRAFT_LATENCY_INTERCEPT_MS == pytest.approx(936.958930)
    assert config.DRAFT_LATENCY_RMSE_MS == pytest.approx(188.412)
    assert qb.draft_expected_ms(0) == pytest.approx(936.958930 + 188.412)
    assert not hasattr(config, "DRAFT_ANSWER_TOKENS")
    assert "664" not in Path(config.__file__).read_text(encoding="utf-8")


def test_stops_are_ordered_and_fund_a_draft():
    assert 0 < config.LOW_MS < config.DEFAULT_MS < config.HIGH_MS
    assert config.LOW_MS - qb.DRAFT_TAIL_MS >= config.DRAFT_P95_MS


def test_no_share_multiplies_a_timeout():
    """The defect was a share on top of a measured stop. All three names are gone."""
    for name in ("DRAFT_SHARE", "REPAIR_SHARE", "SAFETY_FACTOR"):
        assert not hasattr(qb, name), name
