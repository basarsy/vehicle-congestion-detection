# Congestion Level Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace "% of vehicles stopped" with a Free flow / Slow / Congested level from time-averaged speed and occupancy inside a lane region, and add a demo GIF.

**Architecture:** Pure logic (speed per vehicle, region geometry, averaging, level) goes in `congestion.py`, tested with pytest and no heavy dependencies. `congestion_detection.py` computes the occupancy mask with OpenCV, wires the new options and draws the banner and region.

**Tech Stack:** Python 3.12, pytest, OpenCV, Ultralytics YOLOv8, deep_sort_realtime, Docker.

**Spec:** `docs/superpowers/specs/2026-12-10-congestion-level-design.md`

## Global Constraints

- `congestion.py` must not import cv2, numpy, torch or ultralytics.
- All times are video time in seconds (`frame_number / fps`).
- Speed unit: box-heights per second. Occupancy: fraction 0..1, shown as %.
- `--roi` format: `"x1,y1 x2,y2 x3,y3 ..."` in pixels; default whole frame. A vehicle is inside if the bottom-centre of its box is in the polygon.
- `--window` default 30 seconds.
- Footage is not committed; GIF under ~5 MB.
- Commits authored by the user only; no AI attribution.
- Tests run with `.venv/Scripts/python -m pytest -q`; pipeline checks run in the Docker image.

## Review Focus

1. Malformed `--roi` (fewer than 3 points, non-numeric) → clear error, exit 1, not a traceback. Test in Task 2.
2. `--window` of 0 or negative → clear error. Test in Task 3.
3. Empty road for the whole window → Free flow, speed shown as "-". Test in Task 3.
4. Video shorter than the window → a level is still shown after warm-up. Test in Task 3.
5. Region extending past the frame edge → occupancy uses the clipped region; a region entirely off-frame is an error. Checked in Task 4.

---

### Task 1: Report speed from `CongestionMonitor`

**Files:**
- Modify: `congestion.py` (`Status`, `CongestionMonitor.observe`)
- Test: `tests/test_congestion.py`

**Interfaces:**
- Produces: `Status.speed: float | None` — box-heights per second over the movement window; `None` until the window has enough history.

- [ ] **Step 1: Write failing tests**

```python
def test_speed_is_box_heights_per_second():
    # 100 px box moving 5 px/frame = 150 px/s = 1.5 box-heights/s
    boxes = [(100 + 5 * i, 100, 200 + 5 * i, 200) for i in range(FPS)]
    assert run(CongestionMonitor(3.0), "1", boxes).speed == pytest.approx(1.5, rel=0.05)

def test_stationary_speed_is_zero():
    assert run(CongestionMonitor(3.0), "1", still(1.0)).speed == 0

def test_speed_unknown_before_window_filled():
    assert run(CongestionMonitor(3.0), "1", still(0.2)).speed is None
```

- [ ] **Step 2: Run, expect FAIL** (`Status` has no `speed`).
- [ ] **Step 3: Implement.** Add `speed: float | None = None` to `Status`; in `observe`, `speed = moved / (now - oldest_time)` where `moved` is the existing size-relative distance. Existing status fields unchanged.
- [ ] **Step 4: Run all tests, expect PASS.**
- [ ] **Step 5: Commit** "Report vehicle speed from CongestionMonitor".

### Task 2: Lane region parsing and membership

**Files:**
- Modify: `congestion.py`
- Test: `tests/test_region.py`

**Interfaces:**
- Produces: `parse_roi(text: str) -> list[tuple[int, int]]` (raises `ValueError` with a readable message); `point_in_polygon(point: tuple[float, float], polygon: list[tuple[int, int]]) -> bool` (ray casting); `bottom_centre(box) -> tuple[float, float]`.

- [ ] **Step 1: Write failing tests**

```python
def test_parse_roi():
    assert parse_roi("0,0 100,0 100,50") == [(0, 0), (100, 0), (100, 50)]

@pytest.mark.parametrize("bad", ["", "0,0 1,1", "a,b 1,1 2,2", "0,0,0 1,1 2,2"])
def test_parse_roi_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_roi(bad)

def test_point_in_polygon():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square)
    assert not point_in_polygon((15, 5), square)

def test_vehicle_counted_by_where_it_touches_the_road():
    # Box mostly above the region but its bottom edge is inside.
    road = [(0, 100), (200, 100), (200, 200), (0, 200)]
    assert point_in_polygon(bottom_centre((50, 0, 150, 120)), road)
```

- [ ] **Step 2: Run, expect FAIL** (names not defined).
- [ ] **Step 3: Implement** the three functions.
- [ ] **Step 4: Run all tests, expect PASS.**
- [ ] **Step 5: Commit** "Add lane region parsing and membership".

### Task 3: Time-averaged traffic level

**Files:**
- Modify: `congestion.py`
- Test: `tests/test_traffic_meter.py`

**Interfaces:**
- Produces:
  - `class Level(Enum): FREE_FLOW = "Free flow"; SLOW = "Slow"; CONGESTED = "Congested"`
  - `@dataclass Reading: level: Level | None` (`None` while warming up)`, speed: float | None, occupancy: float, vehicles: int`
  - `class TrafficMeter(window=30.0, slow_speed=SLOW_SPEED, jam_speed=JAM_SPEED, jam_occupancy=JAM_OCCUPANCY, warmup=5.0)`; raises `ValueError` if `window <= 0`.
  - `TrafficMeter.add(now: float, speeds: list[float], occupancy: float, vehicles: int) -> Reading`
  - Module constants `SLOW_SPEED = 1.0`, `JAM_SPEED = 0.3`, `JAM_OCCUPANCY = 0.15` (initial values, tuned in Task 5).
- Averaging: keep per-frame samples from the last `window` seconds. Speed = mean of per-frame medians (frames with no speeds add none). Occupancy and vehicles = mean over frames. Level: `CONGESTED` if speed < jam_speed and occupancy >= jam_occupancy; `SLOW` if speed < slow_speed; else `FREE_FLOW` (also when speed is `None`). `level` is `None` until `now - first_sample_time >= warmup`.

- [ ] **Step 1: Write failing tests** (construct with explicit thresholds `slow_speed=1.0, jam_speed=0.3, jam_occupancy=0.15` so tuning does not break them; feed 30 fps samples via a helper)
  - `test_slow_and_crowded_is_congested`: 10 s of speeds `[0.1, 0.2]`, occupancy 0.4 → `CONGESTED`.
  - `test_single_stopped_vehicle_in_empty_road_is_not_congested`: speed `[0.0]`, occupancy 0.02 → `SLOW`.
  - `test_fast_traffic_is_free_flow`: speeds `[2.0, 3.0]`, occupancy 0.4 → `FREE_FLOW`.
  - `test_empty_road_is_free_flow`: no speeds, occupancy 0 → `FREE_FLOW`, `speed is None`.
  - `test_short_stop_does_not_flip_level`: 25 s at speed 2.0 then 5 s at 0.0, occupancy 0.4, window 30 → not `CONGESTED`.
  - `test_sustained_stop_becomes_congested`: same, but 40 s of stop → `CONGESTED`.
  - `test_level_unknown_while_warming_up`: 2 s of data → `level is None`; 6 s with window 30 → a level.
  - `test_window_must_be_positive`: `TrafficMeter(window=0)` raises `ValueError`.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run all tests, expect PASS.**
- [ ] **Step 5: Commit** "Add time-averaged traffic level".

### Task 4: Wire into the pipeline

**Files:**
- Modify: `congestion_detection.py`, `README.md`

**Interfaces:**
- Consumes: `Status.speed`, `parse_roi`, `point_in_polygon`, `bottom_centre`, `TrafficMeter`, `Reading`, `Level`.
- Produces: CLI options `--roi TEXT` and `--window FLOAT`.

- [ ] **Step 1: Arguments.** Add `--roi` and `--window`. Invalid `--roi` or `--window` → `fail(...)` (exit 1). Default region = frame rectangle. Build an ROI mask once (`cv2.fillPoly` on a frame-sized array); if its area is 0 → `fail("Region is outside the video frame")`.
- [ ] **Step 2: Per frame.** `annotate_vehicles` returns the in-region vehicles' boxes and speeds as well as the counts. Vehicles outside the region are drawn grey; inside keep green/red. Occupancy = pixels of (union of in-region boxes ∩ ROI mask) / ROI mask pixels. Feed `TrafficMeter.add`.
- [ ] **Step 3: Draw.** Region outline (thin, yellow). Banner replaces the old summary: `"{LEVEL} | speed {s:.1f} | occupancy {o:.0%} | vehicles {n:.0f}"`, `"Measuring..."` while `level is None`, speed `-` when `None`. Banner colour: green / orange / red by level, white while measuring.
- [ ] **Step 4: Verify in Docker.** Rebuild; run both synthetic videos (`static.mp4`, `horizontal.mp4`) and a malformed `--roi`; inspect the last frame of each. Expected: static → `Congested`; malformed ROI → error message, exit code 1. `pytest` still green.
- [ ] **Step 5: README.** Replace sections 4–5 of "How It Works" and the configuration lists with the new metric, `--roi`, `--window` and the threshold constants (noting they depend on camera angle).
- [ ] **Step 6: Commit** "Show congestion level from speed and occupancy in a lane region".

### Task 5: Real footage, tuning and demo GIF

**Files:**
- Modify: `congestion.py` (threshold constants only), `README.md`
- Create: `docs/demo.gif`

- [ ] **Step 1: Footage.** Download one or two openly licensed traffic clips (Pexels or Wikimedia Commons) with both moving and queued traffic into the scratchpad. Record title, author and licence URL.
- [ ] **Step 2: Tune.** Pick an `--roi` for the clip. Run it; log per-frame speed/occupancy; set `SLOW_SPEED`, `JAM_SPEED`, `JAM_OCCUPANCY` so the level matches what a person sees. Unit tests must stay green (they pass thresholds explicitly).
- [ ] **Step 3: GIF.** Render with ffmpeg in a throwaway container (palette pass), ~6–10 s, ≤ 720 px wide, under 5 MB → `docs/demo.gif`. Inspect sampled frames.
- [ ] **Step 4: README.** GIF at the top, credit line with licence, and the exact command used.
- [ ] **Step 5: Commit** "Add demo GIF and tune thresholds on real footage".
