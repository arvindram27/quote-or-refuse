import pytest

from qr import budget as qb
from qr import config


def test_fits_takes_no_factor():
    assert qb.Budget(125, lambda: 0).fits(100, 25)
    budget = qb.Budget(124, lambda: 0)
    assert not budget.fits(100, 25)
    with pytest.raises(TypeError):
        budget.fits(100, 25, 1.3)


def test_cap_at_exact_contract_time_and_just_under():
    floor = config.MIN_ANSWER_TOKENS_3 + config.ENVELOPE_TOKENS
    required = qb.draft_expected_ms(floor)
    assert qb.draft_cap_for_time(required) == floor
    assert qb.draft_cap_for_time(required - 0.001) == floor - 1
    assert qb.draft_cap_for_time(-1) == 0


def test_left_ms_never_negative():
    now = 0.0

    def clock():
        return now

    budget = qb.Budget(155, clock)
    now = 1
    assert budget.left_ms() == 0


def test_unmeasured_envelope_disables_drafting(monkeypatch):
    monkeypatch.setattr(config, "ENVELOPE_TOKENS", None)
    level = qb.Budget(config.HIGH_MS, lambda: 0).level()
    assert level == "L5"
    assert qb.draft_ceiling(level) is None


@pytest.mark.parametrize(
    ("stop", "level", "ceiling"),
    [(config.LOW_MS, "L3", 247), (config.DEFAULT_MS, "L2", 808), (config.HIGH_MS, "L1", 1399)],
)
def test_levels_at_the_fixed_stops(stop, level, ceiling):
    assert qb.Budget(stop, lambda: 0).level() == level
    assert qb.draft_ceiling(level) == ceiling
    assert ceiling - config.ENVELOPE_TOKENS >= config.MIN_ANSWER_TOKENS_3
    assert config.DRAFT_LATENCY_RMSE_MS > 0
    assert qb.draft_expected_ms(ceiling) + qb.DRAFT_TAIL_MS <= stop
    assert qb.draft_expected_ms(ceiling + 1) + qb.DRAFT_TAIL_MS > stop


def test_custom_budget_uses_the_lower_stop_ceiling_and_preserves_monotonicity():
    low, mid, high = [qb.draft_ceiling(level) for level in ("L3", "L2", "L1")]
    assert low < mid < high
    for stop, level in [(1800, "L3"), (3000, "L3"), (5000, "L2"), (8100, "L1")]:
        assert qb.Budget(stop, lambda: 0).level() == level
