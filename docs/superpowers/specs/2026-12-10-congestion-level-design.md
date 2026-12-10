# Congestion level: speed and occupancy in a lane region

## Why

The project is a graduation project now shown on GitHub, read mostly by
recruiters skimming the README. The current metric ("% of on-screen vehicles
stopped for 3+ s", per frame) fails obvious sanity checks: one parked car in an
empty street reads 100%, curb parking always counts, a red light looks like a
jam, and the number flickers every frame. The new metric must be explainable
in one sentence and survive ten seconds of scrutiny.

## Goals

- One headline result per moment: **Free flow / Slow / Congested**, plus the
  two numbers behind it (speed, occupancy).
- Only vehicles on the road being measured count (lane region).
- Congested requires slow *and* crowded; a single stopped car never qualifies.
- Short stops (a red light) do not flip the level; sustained ones do.
- A demo GIF at the top of the README showing it on real footage.

## Non-goals

- Real-world units (km/h, vehicles/km): no camera calibration.
- Per-camera auto-calibration, lane detection, CSV/metrics export.
- Distinguishing parked vehicles inside the region (the region excludes curbs).

## Approaches considered

- **A. Speed + occupancy in a lane region, time-averaged (chosen).** Mirrors
  how traffic engineering grades congestion (density and speed together).
- B. Keep "% stopped", add region, minimum count and averaging. Smallest
  change, but still a percentage that can't separate crawling from free flow.
- C. Vehicles crossing a line per minute. Ambiguous (empty and jammed roads
  both have low flow), needs minutes of video before it says anything.

## Design

**Lane region.** New `--roi` option: polygon in pixel coordinates,
`"x1,y1 x2,y2 x3,y3 ..."`. Default: the whole frame. A vehicle is inside if
the bottom-centre of its box (where it touches the road) is in the polygon.
The polygon is drawn on the output.

**Per-frame readings** (vehicles inside the region only):
- *Speed*: median speed of vehicles with enough history, in box-heights per
  second, using the existing 0.5 s movement window in `CongestionMonitor`
  (which will report speed alongside its current status).
- *Occupancy*: fraction of the region's area covered by vehicle boxes
  (union, so overlaps count once). Unlike a vehicle count, this does not
  depend on how big the region is.

**Averaging.** Both readings are averaged over the last 30 s of video time
(`--window`, default 30). Frames with no vehicles count as occupancy 0 and add
no speed sample.

**Level.**
- Congested: average speed below `JAM_SPEED` **and** occupancy at least
  `JAM_OCCUPANCY`.
- Slow: average speed below `SLOW_SPEED` (and not congested).
- Free flow: otherwise, including no vehicles.

Thresholds are constants, tuned on the demo footage and documented as
camera-dependent (box height relative to vehicle length varies with camera
angle).

**Display.** Top banner coloured by level, e.g.
`CONGESTED | speed 0.3 | occupancy 42% | vehicles 12`. Per-vehicle green/red
boxes and "slow: X s" labels stay as they are.

**Code layout.** Level, averaging and region tests live in `congestion.py`
(test-first, no heavy dependencies). Drawing and occupancy masks stay in
`congestion_detection.py`.

## Demo

Openly licensed traffic footage (e.g. Pexels), credited in the README. A short
GIF (a few seconds, under ~5 MB) at the top of the README, plus the command
that produced it. Footage itself is not committed.

## Left to the builder

- Exact threshold values (tuned on the footage).
- How to show "warming up" before the window has enough data.
- Whether occupancy is computed with an OpenCV mask or analytically.
