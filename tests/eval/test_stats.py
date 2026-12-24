import pytest

from farabi.eval.stats import BootResult, paired_bootstrap, reasoning_guard_pct, verdict


def test_identical_scores_are_a_tie():
    r = paired_bootstrap([1, 0, 1, 1] * 50, [1, 0, 1, 1] * 50)
    assert r.mean_diff == 0 and verdict(r) == "tie"


def test_clear_gain_is_a_win():
    a = [0] * 600 + [1] * 400
    b = [0] * 400 + [1] * 600  # +20 points, n=1000
    r = paired_bootstrap(a, b)
    assert r.mean_diff == pytest.approx(0.2)
    assert verdict(r) == "win"


def test_small_gain_on_small_sample_is_a_tie():
    a = [0] * 52 + [1] * 48
    b = [0] * 49 + [1] * 51  # +3 points, n=100
    assert verdict(paired_bootstrap(a, b)) == "tie"


def test_clear_drop_is_a_loss():
    a = [0] * 400 + [1] * 600
    b = [0] * 600 + [1] * 400
    assert verdict(paired_bootstrap(a, b)) == "loss"


def test_same_seed_same_interval():
    a = [0.1, 0.5, 0.9, 0.3, 0.7] * 20
    b = [0.2, 0.4, 0.95, 0.35, 0.6] * 20
    assert paired_bootstrap(a, b, seed=3) == paired_bootstrap(a, b, seed=3)


def test_length_mismatch_raises_value_error():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0, 1], [1, 0])


def test_empty_input_raises_value_error():
    with pytest.raises(ValueError):
        paired_bootstrap([], [])


def test_reasoning_guard_boundary():
    assert reasoning_guard_pct(60.0, 58.0) is True
    assert reasoning_guard_pct(60.0, 57.9) is False
    # exact 2-point drops whose float subtraction lands just above 2.0
    assert reasoning_guard_pct(32.2, 30.2) is True
    assert reasoning_guard_pct(4.4, 2.4) is True
    # percentages from item counts on the 500-item reasoning set: 10 items is 2 points
    n = 500
    assert all(reasoning_guard_pct(100 * (k + 10) / n, 100 * k / n) for k in range(n - 9))
    assert not any(reasoning_guard_pct(100 * (k + 11) / n, 100 * k / n) for k in range(n - 10))


def test_verdict_uses_interval_bounds():
    assert verdict(BootResult(mean_diff=0.1, lo=0.01, hi=0.2)) == "win"
    assert verdict(BootResult(mean_diff=-0.1, lo=-0.2, hi=-0.01)) == "loss"
    assert verdict(BootResult(mean_diff=0.1, lo=0.0, hi=0.2)) == "tie"
