#!/usr/bin/env python3
"""
Traffic Congestion Detection using YOLOv8 and Deep SORT

This script detects vehicles in video footage and monitors their movement
to estimate traffic congestion levels. It tracks vehicles across frames
and identifies slow or stopped vehicles to calculate congestion density.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

from congestion import (CongestionMonitor, Level, TrafficMeter, bottom_centre,
                        full_frame_region, parse_roi, point_in_polygon, visible_tracks)

# Vehicle class IDs in COCO dataset
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# Configuration constants
CONGESTION_TIME_SEC = 3
CONFIDENCE_THRESHOLD = 0.3
WINDOW_SEC = 30.0

LEVEL_COLORS = {
    None: (255, 255, 255),             # measuring: white
    Level.FREE_FLOW: (0, 200, 0),      # green
    Level.SLOW: (0, 165, 255),         # orange
    Level.CONGESTED: (0, 0, 255),      # red
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Traffic congestion detection using YOLOv8 and Deep SORT"
    )
    parser.add_argument(
        "input_video",
        type=str,
        nargs='?',
        default="input.mp4",
        help="Path to input video file (default: input.mp4)"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="Path to save output video (optional)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Path to YOLO model weights (default: yolov8n.pt)"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"Confidence threshold for detections (default: {CONFIDENCE_THRESHOLD})"
    )
    parser.add_argument(
        "--congestion-time",
        type=float,
        default=CONGESTION_TIME_SEC,
        help=f"Time threshold for congestion detection in seconds (default: {CONGESTION_TIME_SEC})"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO inference size in pixels; raise it (e.g. 1280) for small, distant "
             "vehicles (default: 640)"
    )
    parser.add_argument(
        "--roi",
        type=str,
        default=None,
        help='Lane region polygon in pixels, e.g. "0,400 1280,400 1280,720 0,720" '
             "(default: whole frame)"
    )
    parser.add_argument(
        "--window",
        type=float,
        default=WINDOW_SEC,
        help=f"Seconds of video averaged into the traffic level (default: {WINDOW_SEC:.0f})"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Don't display video in real-time (useful for headless processing)"
    )
    return parser.parse_args()


def fail(message):
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(1)


def open_video(path):
    """Open a video file and return (capture, fps, width, height, frame_count)."""
    if not Path(path).exists():
        fail(f"Video file not found: {path}")

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        fail(f"Could not open video file: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fail(f"Could not read frame rate of: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, width, height, total_frames


def open_writer(path, fps, width, height):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        fail(f"Could not create output video: {path}")
    return writer


def detect_vehicles(model, frame, confidence, imgsz):
    """Run YOLO on a frame; return vehicle detections in Deep SORT's format."""
    result = model(frame, classes=VEHICLE_CLASSES, conf=confidence, imgsz=imgsz,
                   verbose=False)[0]
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        detections.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf[0]), int(box.cls[0])))
    return detections


def overlay_scale(frame):
    """Grow text and lines on frames wider than 1280 px so they stay readable."""
    return max(1.0, frame.shape[1] / 1280)


def draw_vehicle(frame, box, track_id, status, in_region):
    x1, y1, x2, y2 = box
    k = overlay_scale(frame)
    color = (0, 255, 0) if in_region else (150, 150, 150)
    label = f'ID: {track_id}'
    if in_region and status.congested:
        color = (0, 0, 255)
        label += f" (slow: {status.stopped_for:.1f}s)"

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, round(2 * k))
    cv2.putText(frame, label, (x1, y1 - round(10 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, color, round(2 * k))


def annotate_vehicles(frame, tracks, monitor, video_time, roi):
    """Update each visible vehicle's status and draw it.

    Returns the boxes and known speeds of vehicles inside the region.
    """
    boxes, speeds = [], []
    for track in visible_tracks(tracks):
        box = tuple(map(int, track.to_ltrb()))
        status = monitor.observe(track.track_id, video_time, box)
        height, width = frame.shape[:2]
        in_region = point_in_polygon(bottom_centre(box, width, height), roi)
        draw_vehicle(frame, box, track.track_id, status, in_region)
        if in_region:
            boxes.append(box)
            if status.speed is not None:
                speeds.append(status.speed)
    return boxes, speeds


def region_mask(roi, width, height):
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(roi, dtype=np.int32)], 255)
    return mask


def occupancy(boxes, roi_mask, roi_area):
    """Share of the region covered by vehicle boxes (overlaps counted once)."""
    covered = np.zeros_like(roi_mask)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(covered, (x1, y1), (x2, y2), 255, thickness=-1)
    return cv2.countNonZero(cv2.bitwise_and(covered, roi_mask)) / roi_area


def draw_region(frame, roi):
    cv2.polylines(frame, [np.array(roi, dtype=np.int32)], True, (0, 255, 255),
                  round(2 * overlay_scale(frame)))


def draw_summary(frame, reading):
    level = reading.level.value if reading.level else "Measuring..."
    speed = f"{reading.speed:.1f}" if reading.speed is not None else "-"
    text = (f"{level} | speed {speed} | occupancy {reading.occupancy:.0%}"
            f" | vehicles {reading.vehicles:.0f}")
    k = overlay_scale(frame)
    font, scale, thickness, pad = cv2.FONT_HERSHEY_SIMPLEX, 0.7 * k, round(2 * k), round(10 * k)
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(frame, (0, 0), (w + 2 * pad, h + baseline + 2 * pad), (0, 0, 0), thickness=-1)
    cv2.putText(frame, text, (pad, h + pad), font, scale,
                LEVEL_COLORS[reading.level], thickness)


def main():
    args = parse_args()
    cap, fps, width, height, total_frames = open_video(args.input_video)
    print(f"Video properties: {width}x{height} @ {fps:.2f} FPS, {total_frames} frames")

    if args.roi:
        try:
            roi = parse_roi(args.roi)
        except ValueError as e:
            fail(f"Invalid --roi: {e}")
    else:
        roi = full_frame_region(width, height)
    roi_mask = region_mask(roi, width, height)
    roi_area = cv2.countNonZero(roi_mask)
    if roi_area == 0:
        fail("Region (--roi) is outside the video frame")

    try:
        meter = TrafficMeter(window=args.window)
    except ValueError as e:
        fail(f"Invalid --window: {e}")

    try:
        model = YOLO(args.model)
        print(f"Loaded YOLO model: {args.model}")
    except Exception as e:
        fail(f"Could not load YOLO model: {e}")

    tracker = DeepSort(max_age=15)
    monitor = CongestionMonitor(congestion_time=args.congestion_time)

    writer = None
    if args.output:
        writer = open_writer(args.output, fps, width, height)
        print(f"Output video will be saved to: {args.output}")

    frame_number = 0
    start_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_number += 1
            # Video time, not wall-clock time, so results don't depend on processing speed
            video_time = frame_number / fps

            detections = detect_vehicles(model, frame, args.confidence, args.imgsz)
            tracks = tracker.update_tracks(detections, frame=frame)
            draw_region(frame, roi)
            boxes, speeds = annotate_vehicles(frame, tracks, monitor, video_time, roi)
            # Free data for vehicles that left the scene
            monitor.forget_stale(video_time)
            reading = meter.add(video_time, speeds,
                                occupancy(boxes, roi_mask, roi_area), len(boxes))
            draw_summary(frame, reading)

            if frame_number % 30 == 0:
                elapsed = time.time() - start_time
                progress = (frame_number / total_frames) * 100 if total_frames > 0 else 0
                print(f"Progress: {progress:.1f}% | Processing: {frame_number / elapsed:.1f} FPS")

            if writer:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Traffic Congestion Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Stopped by user")
                    break

        elapsed = time.time() - start_time
        print("\nProcessing complete!")
        print(f"Total time: {elapsed:.2f}s")
        if elapsed > 0:
            print(f"Average FPS: {frame_number / elapsed:.2f}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        cap.release()
        if writer:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
