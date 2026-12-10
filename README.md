# Traffic Congestion Detection using YOLOv8 and Deep SORT

This project implements a real-time traffic congestion detection system using advanced object detection and multi-object tracking techniques. It detects vehicles in video footage and monitors their movement to estimate traffic congestion levels on roads.

---

## Project Overview

Traffic congestion is a critical problem in urban areas, leading to wasted time, increased pollution, and economic losses. Automated systems that can detect congestion levels from video streams can help in traffic management and urban planning.

This project combines the powerful YOLOv8 object detection model with the Deep SORT tracking algorithm to:

- Detect vehicles frame-by-frame in a video stream.
- Track each vehicle across frames with a unique ID.
- Analyze vehicle movement patterns to identify slow or stopped vehicles.
- Calculate congestion as the percentage of vehicles that have been slow for a specific time window.
- Visually display tracked vehicles and congestion information on the video.
- Save processed videos with annotations (optional).

---

## Features

- **Real-time Processing**: Process video files with real-time visualization
- **Command-Line Interface**: Flexible configuration via command-line arguments
- **Output Video Saving**: Option to save processed videos with annotations
- **Memory Management**: Automatic cleanup of old tracking data to prevent memory leaks
- **Error Handling**: Robust error handling for file operations and model loading
- **Progress Tracking**: Real-time progress indicators and FPS monitoring
- **Headless Mode**: Process videos without display (useful for servers)

---

## Installation

### Option A: Docker (recommended)

Build the image once (CPU-only PyTorch):

```bash
docker build -t vehicle-congestion-detection .
```

Put your video in a folder and mount it at `/data`. The annotated video is written back to the same folder:

```bash
# Reads ./input.mp4, writes ./output.mp4
docker run --rm -v "$PWD:/data" vehicle-congestion-detection

# Custom file names and options
docker run --rm -v "$PWD:/data" vehicle-congestion-detection /data/traffic.mp4 -o /data/traffic_out.mp4 --congestion-time 5
```

On Windows PowerShell use `-v "${PWD}:/data"`. The container always runs headless (`--no-display`).

### Option B: Local Python

Requires Python 3.12 (the tested version). Install the pinned dependencies:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

Drop `--extra-index-url` to get the default (CUDA) PyTorch build for GPU use.

### Running the tests

The congestion logic lives in `congestion.py` and has no OpenCV/YOLO dependency, so the tests only need pytest:

```bash
pip install pytest
pytest
```

---

## Usage

### Basic Usage

```bash
# Process video with default settings (defaults to input.mp4)
python congestion_detection.py

# Specify input video file
python congestion_detection.py my_video.mp4

# Save output video with annotations
python congestion_detection.py input.mp4 -o output.mp4

# Process without displaying video (headless mode)
python congestion_detection.py input.mp4 -o output.mp4 --no-display
```

### Command-Line Arguments

```bash
python congestion_detection.py [INPUT_VIDEO] [OPTIONS]

Arguments:
  INPUT_VIDEO              Path to input video file (default: input.mp4)

Options:
  -o, --output PATH        Path to save output video (optional)
  --model PATH             Path to YOLO model weights (default: yolov8n.pt)
  --confidence FLOAT       Confidence threshold for detections (default: 0.3)
  --congestion-time FLOAT  Time threshold for congestion in seconds (default: 3.0)
  --no-display             Don't display video in real-time (headless mode)
  -h, --help               Show help message
```

### Examples

```bash
# Use custom confidence threshold
python congestion_detection.py video.mp4 --confidence 0.5

# Adjust congestion detection time
python congestion_detection.py video.mp4 --congestion-time 5.0

# Use different YOLO model (e.g., larger model for better accuracy)
python congestion_detection.py video.mp4 --model yolov8m.pt

# Full example with all options
python congestion_detection.py input.mp4 -o output.mp4 --confidence 0.4 --congestion-time 4.0 --no-display
```

---

## How It Works: Step-by-Step Code Explanation

### 1. Initialization

- **YOLOv8 Model:** The script loads a pretrained YOLOv8 model (default: `yolov8n.pt`) from Ultralytics to detect objects in each video frame. The model can be customized via command-line arguments.
- **Deep SORT Tracker:** Deep SORT is initialized to track detected vehicles consistently across frames by associating detections with existing tracked objects.
- **Video Processing:** The input video file is opened with OpenCV for frame-by-frame processing. Error handling ensures the video file exists and can be opened.
- **Congestion Monitor:** A `CongestionMonitor` (in `congestion.py`) keeps, per vehicle ID, a short history of box centres, the time the vehicle stopped, and the time it was last seen.

### 2. Processing Each Video Frame

- The video is read frame-by-frame in a loop.
- Each frame is passed through the YOLOv8 model to detect objects.
- The script filters detections to keep only vehicle classes (car, motorcycle, bus, truck) with confidence above the specified threshold (default: 0.3).
- Bounding boxes and associated info are prepared as detections for Deep SORT.

### 3. Tracking Vehicles

- Deep SORT updates tracks with the new detections, maintaining consistent IDs for each vehicle.
- Only confirmed tracks that were matched to a detection in the current frame are used. Deep SORT keeps unmatched tracks alive for a few frames with predicted boxes; those are skipped so vehicles that already left the scene are not drawn or counted.
- Each frame is timestamped with its **video time** (`frame_number / fps`), so results are the same regardless of how fast the machine processes the video.
- Data for vehicles not seen for 1 second is discarded, so memory stays bounded on long videos.

### 4. Congestion Detection Logic

- For each vehicle, the script measures how far its box centre moved (in any direction) over the last 0.5 seconds of video (`MOVEMENT_WINDOW_SEC`).
- The distance is divided by the box height, so the threshold works at any resolution and for near and far vehicles alike. Moving less than 10% of its own height (`MOVEMENT_THRESHOLD`) in that window counts as stopped; this also tolerates small bounding-box jitter.
- If the vehicle is stopped, a congestion timer starts.
- If the duration exceeds `CONGESTION_TIME_SEC` (default: 3 seconds), the vehicle is marked as congested (slow).
- If the vehicle starts moving again, the congestion timer is reset.
- Congested vehicles are highlighted with red bounding boxes and labeled with `(slow: X.Xs)` showing the duration.

### 5. Congestion Density Calculation

- The congestion density is calculated as the ratio of congested vehicles to total tracked vehicles, expressed as a percentage.
- This value is displayed on the video frame in real-time along with vehicle count and frame information.

### 6. Visualization and Output

- The script draws bounding boxes and labels for each tracked vehicle on the video frames.
- Green boxes represent normal movement, red boxes indicate congestion.
- Congestion percentage, vehicle count, and frame information are shown on the top-left corner.
- If an output path is specified, the processed video is saved with all annotations.
- Pressing `q` exits the video window (if display is enabled).
- Progress indicators show processing FPS and completion percentage every 30 frames.

---

## Configuration Parameters

You can adjust the following parameters either by modifying constants in the code or via command-line arguments:

### Via Command-Line Arguments (Recommended)

- **`--confidence`**: Confidence threshold for detections (default: 0.3)
- **`--congestion-time`**: Time threshold in seconds for congestion detection (default: 3.0)
- **`--model`**: Path to YOLO model weights (default: yolov8n.pt)

### Via Code Constants

- **`CONGESTION_TIME_SEC`**: Default time threshold for congestion (3 seconds)
- **`CONFIDENCE_THRESHOLD`**: Default confidence threshold (0.3)
- **`MOVEMENT_WINDOW_SEC`** (`congestion.py`): Time window used to measure movement (0.5 seconds)
- **`MOVEMENT_THRESHOLD`** (`congestion.py`): Minimum movement, as a fraction of box height, to count as moving (0.1)
- **`FORGET_AFTER_SEC`** (`congestion.py`): Discard a vehicle's data after it is unseen this long (1 second)
- **`VEHICLE_CLASSES`**: COCO class IDs for vehicles [2, 3, 5, 7] (car, motorcycle, bus, truck)

---

## Performance Tips

- **Model Selection**: Use `yolov8n.pt` (nano) for speed, `yolov8m.pt` or `yolov8l.pt` for better accuracy
- **Headless Mode**: Use `--no-display` flag for faster processing on servers without GUI
- **Confidence Threshold**: Increase confidence threshold to reduce false detections and improve speed
- **Video Resolution**: Lower resolution videos process faster but may reduce detection accuracy

