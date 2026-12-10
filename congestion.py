"""
Per-vehicle congestion logic, independent of OpenCV, YOLO and Deep SORT.

All times are video timestamps in seconds (frame_index / fps), so results
do not depend on how fast the machine processes the video.
"""

import math
from collections import deque
from dataclasses import dataclass

# A vehicle is "moving" if its box centre travelled at least this fraction
# of its own box height within MOVEMENT_WINDOW_SEC. Relative to box size so
# it works at any resolution and for near and far vehicles alike.
MOVEMENT_WINDOW_SEC = 0.5
MOVEMENT_THRESHOLD = 0.1

# Forget a vehicle's data once it has not been seen for this long.
FORGET_AFTER_SEC = 1.0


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


def point_in_polygon(point, polygon):
    """Ray casting: count polygon edges crossed by a ray going right from the point."""
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def bottom_centre(box):
    """Where a vehicle's box touches the road."""
    x1, _, x2, y2 = box
    return ((x1 + x2) / 2, y2)
