"""
Per-vehicle congestion logic, independent of OpenCV, YOLO and Deep SORT.

All times are video timestamps in seconds (frame_index / fps), so results
do not depend on how fast the machine processes the video.
"""

import math
import statistics
from collections import deque
from dataclasses import dataclass
from enum import Enum

# A vehicle is "moving" if its box centre travelled at least this fraction
# of its own box height within MOVEMENT_WINDOW_SEC. Relative to box size so
# it works at any resolution and for near and far vehicles alike.
MOVEMENT_WINDOW_SEC = 0.5
MOVEMENT_THRESHOLD = 0.1

# Forget a vehicle's data once it has not been seen for this long.
FORGET_AFTER_SEC = 1.0

# Traffic level thresholds. Speed is in box-heights per second, so these
# depend on camera angle (a box seen from above is a car length, from the
# side only a car height). Occupancy is the share of the region covered.
SLOW_SPEED = 0.7
JAM_SPEED = 0.35
JAM_OCCUPANCY = 0.15


@dataclass
class Status:
    congested: bool
    stopped_for: float  # seconds the vehicle has been stopped, 0 if moving
    speed: float | None = None  # box-heights per second; None until enough history


class CongestionMonitor:
    def __init__(self, congestion_time,
                 movement_window=MOVEMENT_WINDOW_SEC,
                 movement_threshold=MOVEMENT_THRESHOLD,
                 forget_after=FORGET_AFTER_SEC):
        self.congestion_time = congestion_time
        self.movement_window = movement_window
        self.movement_threshold = movement_threshold
        self.forget_after = forget_after
        self._history = {}      # track_id -> deque of (time, cx, cy)
        self._stopped_since = {}  # track_id -> time the vehicle stopped
        self._last_seen = {}    # track_id -> time last observed

    def observe(self, track_id, now, ltrb):
        """Record the vehicle's box at video time `now` and return its status."""
        x1, y1, x2, y2 = ltrb
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        box_height = max(y2 - y1, 1)

        self._last_seen[track_id] = now
        history = self._history.setdefault(track_id, deque())
        history.append((now, cx, cy))
        # Keep exactly one sample at or before the start of the window.
        while len(history) >= 2 and history[1][0] <= now - self.movement_window:
            history.popleft()

        oldest_time, old_cx, old_cy = history[0]
        if oldest_time > now - self.movement_window:
            return Status(False, 0.0)  # not enough history yet

        moved = math.hypot(cx - old_cx, cy - old_cy) / box_height
        speed = moved / (now - oldest_time)
        if moved >= self.movement_threshold:
            self._stopped_since.pop(track_id, None)
            return Status(False, 0.0, speed)

        stopped_for = now - self._stopped_since.setdefault(track_id, now)
        return Status(stopped_for >= self.congestion_time, stopped_for, speed)

    def forget_stale(self, now):
        """Drop all data for vehicles not seen within `forget_after` seconds."""
        stale = [tid for tid, seen in self._last_seen.items()
                 if now - seen > self.forget_after]
        for tid in stale:
            del self._last_seen[tid]
            self._history.pop(tid, None)
            self._stopped_since.pop(tid, None)

    def __len__(self):
        return len(self._last_seen)


def visible_tracks(tracks):
    """Confirmed tracks matched to a detection in the current frame.

    Deep SORT keeps unmatched tracks alive for `max_age` frames using
    predicted boxes; those are not real observations and are skipped.
    """
    return [t for t in tracks if t.is_confirmed() and t.time_since_update == 0]


def parse_roi(text):
    """Parse a polygon written as "x1,y1 x2,y2 x3,y3 ..." (pixels)."""
    points = []
    for pair in text.split():
        parts = pair.split(",")
        if len(parts) != 2:
            raise ValueError(f"Region point {pair!r} must be written as x,y")
        try:
            points.append((int(parts[0]), int(parts[1])))
        except ValueError:
            raise ValueError(f"Region point {pair!r} must contain whole numbers") from None
    if len(points) < 3:
        raise ValueError("Region needs at least 3 points, e.g. \"0,400 1280,400 1280,720\"")
    return points


def _on_segment(point, a, b):
    (x, y), (x1, y1), (x2, y2) = point, a, b
    cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
    return (abs(cross) < 1e-9 and min(x1, x2) <= x <= max(x1, x2)
            and min(y1, y2) <= y <= max(y1, y2))


def point_in_polygon(point, polygon):
    """True if the point is inside the polygon or on its border.

    Ray casting: count polygon edges crossed by a ray going right from the point.
    """
    x, y = point
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    if any(_on_segment(point, a, b) for a, b in edges):
        return True
    inside = False
    for (x1, y1), (x2, y2) in edges:
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def bottom_centre(box, width, height):
    """Where a vehicle's box touches the road, clamped to the frame.

    Clamping matters because detector and tracker boxes can reach or pass
    the frame edge, and the nearest vehicles sit at the bottom of the frame.
    """
    x1, _, x2, y2 = box
    x = min(max((x1 + x2) / 2, 0), width - 1)
    y = min(max(y2, 0), height - 1)
    return (x, y)


class Level(Enum):
    FREE_FLOW = "Free flow"
    SLOW = "Slow"
    CONGESTED = "Congested"


@dataclass
class Reading:
    level: Level | None   # None while warming up
    speed: float | None   # average speed, None if no vehicle had a speed
    occupancy: float      # average share of the region covered, 0..1
    vehicles: float       # average number of vehicles in the region


class TrafficMeter:
    """Averages per-frame speed and occupancy over a time window into a level.

    Congested means slow *and* crowded, so a single stopped vehicle on an
    empty road never counts as a jam; averaging over the window means a
    short stop such as a red light does not flip the level.
    """

    def __init__(self, window=30.0, slow_speed=SLOW_SPEED, jam_speed=JAM_SPEED,
                 jam_occupancy=JAM_OCCUPANCY, warmup=5.0):
        if window <= 0:
            raise ValueError("Averaging window must be positive")
        self.window = window
        self.slow_speed = slow_speed
        self.jam_speed = jam_speed
        self.jam_occupancy = jam_occupancy
        self.warmup = min(warmup, window)
        self._samples = deque()  # (time, median speed or None, occupancy, vehicles)
        self._first_time = None

    def add(self, now, speeds, occupancy, vehicles):
        """Add one frame's readings for the vehicles in the region."""
        if self._first_time is None:
            self._first_time = now
        median = statistics.median(speeds) if speeds else None
        self._samples.append((now, median, occupancy, vehicles))
        while self._samples[0][0] <= now - self.window:
            self._samples.popleft()

        speed_samples = [s[1] for s in self._samples if s[1] is not None]
        speed = statistics.fmean(speed_samples) if speed_samples else None
        occupancy = statistics.fmean(s[2] for s in self._samples)
        vehicles = statistics.fmean(s[3] for s in self._samples)

        level = None
        if now - self._first_time >= self.warmup:
            level = self._classify(speed, occupancy)
        return Reading(level, speed, occupancy, vehicles)

    def _classify(self, speed, occupancy):
        if speed is None or speed >= self.slow_speed:
            return Level.FREE_FLOW
        if speed < self.jam_speed and occupancy >= self.jam_occupancy:
            return Level.CONGESTED
        return Level.SLOW


def full_frame_region(width, height):
    """Default lane region: the whole frame."""
    return [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
