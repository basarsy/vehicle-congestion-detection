import pytest

from congestion import CongestionMonitor, visible_tracks

FPS = 30


def run(monitor, track_id, boxes, start_frame=0):
    """Feed one box per frame, as video timestamps; return the last status."""
    status = None
    for i, box in enumerate(boxes, start=start_frame):
        status = monitor.observe(track_id, i / FPS, box)
    return status


def still(seconds, box=(100, 100, 200, 200)):
    return [box] * int(seconds * FPS + 1)


# Bug 1: duration must come from video time, not wall-clock time.
# This loop runs in milliseconds; a wall-clock timer would never reach 3 s.
def test_stationary_vehicle_is_congested_after_threshold_in_video_time():
    monitor = CongestionMonitor(congestion_time=3.0)
    status = run(monitor, "1", still(3.5))
    assert status.congested
    assert 2.9 < status.stopped_for < 3.5


def test_stationary_vehicle_is_not_congested_before_threshold():
    monitor = CongestionMonitor(congestion_time=3.0)
    status = run(monitor, "1", still(2.0))
    assert not status.congested


# Bug 2: horizontal motion must count as moving.
def test_vehicle_moving_horizontally_is_never_congested():
    monitor = CongestionMonitor(congestion_time=3.0)
    # 100 px tall box moving right at 5 px/frame (150 px/s), y fixed.
    boxes = [(100 + 5 * i, 100, 200 + 5 * i, 200) for i in range(5 * FPS)]
    status = run(monitor, "1", boxes)
    assert not status.congested
    assert status.stopped_for == 0


# Bug 2: box jitter of a few pixels must not reset the stop timer.
def test_stopped_vehicle_with_box_jitter_is_congested():
    monitor = CongestionMonitor(congestion_time=3.0)
    jitter = [-3, 2, -1, 3, 0, -2]  # +-3 px on a 100 px box
    boxes = [(100 + j, 100 + j, 200 + j, 200 + j)
             for j in (jitter[i % len(jitter)] for i in range(4 * FPS))]
    status = run(monitor, "1", boxes)
    assert status.congested


# Bug 2: threshold is relative to vehicle size, so a slowly creeping
# distant (small) vehicle still counts as moving.
def test_small_distant_vehicle_creeping_forward_counts_as_moving():
    monitor = CongestionMonitor(congestion_time=3.0)
    # 20 px tall box moving 0.2 px/frame -> 3 px per 0.5 s = 15% of its height.
    boxes = [(50, 50 + 0.2 * i, 70, 70 + 0.2 * i) for i in range(5 * FPS)]
    status = run(monitor, "1", boxes)
    assert not status.congested


def test_moving_again_resets_stop_timer():
    monitor = CongestionMonitor(congestion_time=3.0)
    run(monitor, "1", still(3.5))
    moving = [(100, 100 + 5 * i, 200, 200 + 5 * i) for i in range(1, FPS)]
    status = run(monitor, "1", moving, start_frame=len(still(3.5)))
    assert not status.congested
    assert status.stopped_for == 0


# Bug 3: data for vehicles that never stopped must also be freed.
def test_unseen_vehicles_are_forgotten_whether_or_not_they_stopped():
    monitor = CongestionMonitor(congestion_time=3.0)
    run(monitor, "moving", [(0, 10 * i, 50, 50 + 10 * i) for i in range(FPS)])
    run(monitor, "stopped", still(1.0))
    assert len(monitor) == 2

    monitor.forget_stale(now=10.0)

    assert len(monitor) == 0


def test_recently_seen_vehicles_are_kept():
    monitor = CongestionMonitor(congestion_time=3.0)
    run(monitor, "1", still(1.0))
    monitor.forget_stale(now=1.2)
    assert len(monitor) == 1


# Bug 4: confirmed tracks that were not matched this frame are only
# Kalman predictions (e.g. a car that already left the frame).
class FakeTrack:
    """Stand-in exposing the deep_sort_realtime Track members we rely on."""

    def __init__(self, track_id, confirmed, time_since_update):
        self.track_id = track_id
        self.time_since_update = time_since_update
        self._confirmed = confirmed

    def is_confirmed(self):
        return self._confirmed

    def to_ltrb(self):
        return (0, 0, 10, 10)


def test_visible_tracks_keeps_only_confirmed_tracks_matched_this_frame():
    tracks = [
        FakeTrack("matched", confirmed=True, time_since_update=0),
        FakeTrack("predicted", confirmed=True, time_since_update=3),
        FakeTrack("tentative", confirmed=False, time_since_update=0),
    ]
    assert [t.track_id for t in visible_tracks(tracks)] == ["matched"]


# Speed, in box-heights per second, for the traffic level.
def test_speed_is_box_heights_per_second():
    # 100 px box moving 5 px/frame = 150 px/s = 1.5 box-heights/s
    boxes = [(100 + 5 * i, 100, 200 + 5 * i, 200) for i in range(FPS)]
    assert run(CongestionMonitor(3.0), "1", boxes).speed == pytest.approx(1.5, rel=0.05)


def test_stationary_speed_is_zero():
    assert run(CongestionMonitor(3.0), "1", still(1.0)).speed == 0


def test_speed_unknown_before_window_filled():
    assert run(CongestionMonitor(3.0), "1", still(0.2)).speed is None
