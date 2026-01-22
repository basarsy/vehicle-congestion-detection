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
from collections import deque
from pathlib import Path

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

# Vehicle class IDs in COCO dataset
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

# Configuration constants
CONGESTION_TIME_SEC = 3
Y_HISTORY_LENGTH = 5
CONFIDENCE_THRESHOLD = 0.3
MOVEMENT_THRESHOLD = 2  # pixels - minimum movement to consider vehicle moving


def cleanup_old_tracks(track_start_times, track_y_history, last_seen_frame,
                       current_frame, active_track_ids, max_frames_since_seen=30):
    """Remove tracking data for tracks that haven't been seen recently."""
    stale_ids = []
    for track_id in list(track_start_times.keys()):
        if track_id not in active_track_ids:
            frames_since_seen = current_frame - last_seen_frame.get(track_id, current_frame)
            if frames_since_seen > max_frames_since_seen:
                stale_ids.append(track_id)
    
    for track_id in stale_ids:
        track_start_times.pop(track_id, None)
        track_y_history.pop(track_id, None)
        last_seen_frame.pop(track_id, None)


def main():
    """Main function to process video for traffic congestion detection."""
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
        "--no-display",
        action="store_true",
        help="Don't display video in real-time (useful for headless processing)"
    )
    
    args = parser.parse_args()
    
    # Initialize YOLO model
    try:
        model = YOLO(args.model)
        print(f"Loaded YOLO model: {args.model}")
    except Exception as e:
        print(f"Error loading YOLO model: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Initialize Deep SORT tracker
    tracker = DeepSort(max_age=15)
    
    # Check if video file exists
    video_path = args.input_video
    if not Path(video_path).exists():
        print(f"Error: Video file not found: {video_path}", file=sys.stderr)
        sys.exit(1)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}", file=sys.stderr)
        sys.exit(1)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video properties: {width}x{height} @ {fps} FPS, {total_frames} frames")
    
    # Setup video writer if output path provided
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        print(f"Output video will be saved to: {args.output}")
    
    # Tracking data structures
    track_start_times = {}
    track_y_history = {}
    last_seen_frame = {}
    
    current_frame_count = 0
    start_time = time.time()
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            current_time = time.time()
            current_frame_count += 1

            # Detect vehicles using YOLO
            results = model(frame, verbose=False)

            detections = []
            active_track_ids = set()

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])

                    if conf < args.confidence:
                        continue

                    if cls in VEHICLE_CLASSES:
                        detections.append(([x1, y1, x2 - x1, y2 - y1], conf, cls))

            # Update tracker
            tracks = tracker.update_tracks(detections, frame=frame)

            congested_vehicles = 0
            total_tracked = 0

            for track in tracks:
                if not track.is_confirmed():
                    continue

                track_id = track.track_id
                active_track_ids.add(track_id)
                last_seen_frame[track_id] = current_frame_count

                ltrb = track.to_ltrb()
                x1, y1, x2, y2 = map(int, ltrb)
                center_y = int((y1 + y2) / 2)

                # Initialize history if needed
                if track_id not in track_y_history:
                    track_y_history[track_id] = deque(maxlen=Y_HISTORY_LENGTH)
                track_y_history[track_id].append(center_y)

                y_positions = track_y_history[track_id]
                
                # Need enough history to analyze
                if len(y_positions) < Y_HISTORY_LENGTH:
                    total_tracked += 1
                    color = (0, 255, 0)
                    label = f'ID: {track_id}'
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, y1 - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    continue

                # Calculate movement
                delta_y = y_positions[-1] - y_positions[0]
                
                # Check if vehicle is moving (has significant movement)
                is_moving = abs(delta_y) >= MOVEMENT_THRESHOLD
                
                if not is_moving:
                    # Vehicle appears stopped or moving very slowly
                    if track_id not in track_start_times:
                        track_start_times[track_id] = current_time
                    
                    duration = current_time - track_start_times[track_id]
                    is_congested = duration >= args.congestion_time
                else:
                    # Vehicle is moving, reset congestion timer
                    track_start_times.pop(track_id, None)
                    is_congested = False
                    duration = 0

                total_tracked += 1

                color = (0, 255, 0)
                label = f'ID: {track_id}'

                if is_congested:
                    congested_vehicles += 1
                    color = (0, 0, 255)
                    label += f" (slow: {duration:.1f}s)"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Cleanup old tracks to prevent memory leak
            cleanup_old_tracks(track_start_times, track_y_history, last_seen_frame,
                             current_frame_count, active_track_ids)

            # Calculate congestion density
            density = (congested_vehicles / total_tracked * 100) if total_tracked > 0 else 0
            density = round(density, 2)

            # Display info
            info_text = f"Congestion: {density}% | Vehicles: {total_tracked} | Frame: {current_frame_count}/{total_frames}"
            cv2.putText(frame, info_text, (10, 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Progress indicator
            if current_frame_count % 30 == 0:
                elapsed = time.time() - start_time
                fps_actual = current_frame_count / elapsed if elapsed > 0 else 0
                progress = (current_frame_count / total_frames) * 100 if total_frames > 0 else 0
                print(f"Progress: {progress:.1f}% | Processing: {fps_actual:.1f} FPS")

            # Write frame if output specified
            if writer:
                writer.write(frame)

            # Display frame
            if not args.no_display:
                cv2.imshow("Traffic Congestion Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("Stopped by user")
                    break
        
        elapsed = time.time() - start_time
        print(f"\nProcessing complete!")
        print(f"Total time: {elapsed:.2f}s")
        print(f"Average FPS: {current_frame_count / elapsed:.2f}" if elapsed > 0 else "")
        
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error during processing: {e}", file=sys.stderr)
        raise
    finally:
        cap.release()
        if writer:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
