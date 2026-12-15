from qr.budget import Budget


def test_fits_respects_factor_and_tail():
    now = 0.0

    def clock():
        return now

    budget = Budget(155, clock)
    assert budget.fits(100, 25)
    now = 0.001
    assert budget.left_ms() == 154
    assert not budget.fits(100, 25)
    assert budget.fits(100, 25, factor=1.2)
    now = 1
    assert budget.left_ms() == 0


def test_level_l0_when_everything_fits():
    assert Budget(1200, lambda: 0).level(100) == "L0"


def test_level_l1_when_round_two_does_not_fit():
    assert Budget(550, lambda: 0).level(100) == "L1"


def test_level_l2_when_no_repair_fits():
    assert Budget(250, lambda: 0).level(100) == "L2"
    assert Budget(150, lambda: 0).level(100) == "L3"
    assert Budget(100, lambda: 0).level(100) == "L4"


def test_level_l5_when_draft_does_not_fit():
    assert Budget(50, lambda: 0).level(100) == "L5"
