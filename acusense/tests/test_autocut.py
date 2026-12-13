"""The advisory auto-cut monitor: 3 consecutive confident non-healthy windows (p >= 0.8)."""
from acusense_common import AutoCutMonitor


def test_fires_after_three_consecutive_confident_alarms():
    m = AutoCutMonitor()
    assert not m.update(1, 0.9)
    assert not m.update(1, 0.85)
    assert m.update(2, 0.95)          # class may change between windows; any non-healthy counts


def test_low_probability_resets_the_count():
    m = AutoCutMonitor()
    m.update(1, 0.9)
    m.update(1, 0.9)
    assert not m.update(1, 0.79)      # below 0.8
    assert not m.update(1, 0.9)
    assert not m.update(1, 0.9)
    assert m.update(1, 0.9)


def test_healthy_prediction_resets():
    m = AutoCutMonitor()
    m.update(1, 0.99)
    m.update(1, 0.99)
    assert not m.update(0, 0.99)
    assert m.count == 0


def test_missing_prediction_resets():
    m = AutoCutMonitor()
    m.update(2, 0.99)
    assert not m.update(None, None)
    assert m.count == 0


def test_exactly_at_threshold_counts():
    m = AutoCutMonitor()
    for _ in range(2):
        m.update(1, 0.8)
    assert m.update(1, 0.8)


def test_fires_once_then_rearms():
    m = AutoCutMonitor()
    results = [m.update(1, 0.9) for _ in range(6)]
    assert results == [False, False, True, False, False, True]
