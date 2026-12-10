import pytest

from congestion import Level, TrafficMeter

FPS = 30


def meter(window=30.0):
    return TrafficMeter(window=window, slow_speed=1.0, jam_speed=0.3, jam_occupancy=0.15)


def feed(m, seconds, speeds, occupancy, start=0.0):
    """Add one sample per frame for `seconds` of video; return the last reading."""
    reading = None
    for i in range(int(seconds * FPS)):
        reading = m.add(start + i / FPS, speeds, occupancy, len(speeds))
    return reading


def test_slow_and_crowded_is_congested():
    assert feed(meter(), 10, [0.1, 0.2], 0.4).level is Level.CONGESTED


def test_single_stopped_vehicle_in_empty_road_is_not_congested():
    assert feed(meter(), 10, [0.0], 0.02).level is Level.SLOW


def test_fast_traffic_is_free_flow():
    assert feed(meter(), 10, [2.0, 3.0], 0.4).level is Level.FREE_FLOW


def test_empty_road_is_free_flow():
    reading = feed(meter(), 10, [], 0.0)
    assert reading.level is Level.FREE_FLOW
    assert reading.speed is None
    assert reading.vehicles == 0


def test_reading_reports_averages():
    reading = feed(meter(), 10, [0.5, 1.0, 1.5], 0.25)
    assert reading.speed == pytest.approx(1.0)  # median of the frame
    assert reading.occupancy == pytest.approx(0.25)
    assert reading.vehicles == pytest.approx(3)


def test_short_stop_does_not_flip_level():
    m = meter(window=30)
    feed(m, 25, [2.0], 0.4)
    assert feed(m, 5, [0.0], 0.4, start=25).level is not Level.CONGESTED


def test_sustained_stop_becomes_congested():
    m = meter(window=30)
    feed(m, 25, [2.0], 0.4)
    assert feed(m, 40, [0.0], 0.4, start=25).level is Level.CONGESTED


def test_level_unknown_while_warming_up():
    assert feed(meter(), 2, [0.0], 0.4).level is None
    assert feed(meter(), 6, [0.0], 0.4).level is not None


@pytest.mark.parametrize("window", [0, -5])
def test_window_must_be_positive(window):
    with pytest.raises(ValueError):
        TrafficMeter(window=window)
