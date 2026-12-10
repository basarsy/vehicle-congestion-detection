# Traffic Congestion Detection using YOLOv8 and Deep SORT

![Demo: queued city traffic graded Congested, then a motorway graded Free flow](docs/demo.gif)

*Top-left banner: the traffic level for the road, with average speed, occupancy and vehicle count. Yellow outline: the lane region being measured. Footage credits [below](#demo-footage).*

This project implements a traffic congestion detection system using advanced object detection and multi-object tracking techniques. It detects vehicles in video footage and monitors their movement to estimate traffic congestion levels on roads.

---

## Project Overview

Traffic congestion is a critical problem in urban areas, leading to wasted time, increased pollution, and economic losses. Automated systems that can detect congestion levels from video streams can help in traffic management and urban planning.

This project combines the powerful YOLOv8 object detection model with the Deep SORT tracking algorithm to:

- Detect vehicles frame-by-frame in a video stream.
- Track each vehicle across frames with a unique ID.
- Analyze vehicle movement patterns to identify slow or stopped vehicles.
- Grade traffic in a lane region as **Free flow**, **Slow** or **Congested** from the vehicles' speed and how much of the road they cover, averaged over time.
- Visually display tracked vehicles and congestion information on the video.
- Save processed videos with annotations (optional).

---

## Features

- **Live Preview**: Watch the annotated video while it is processed (about 12–17 FPS on CPU with the default model in our tests)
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

To use a larger YOLO model, pass its name, e.g. `--model yolov8s.pt`. It is downloaded into your mounted folder on first use and reused after that.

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
  --congestion-time FLOAT  Seconds a vehicle must be stopped to be marked slow (default: 3.0)
  --imgsz INT              YOLO inference size; raise for small, distant vehicles (default: 640)
  --roi "X,Y X,Y X,Y ..."  Lane region polygon in pixels (default: whole frame)
  --window FLOAT           Seconds of video averaged into the traffic level (default: 30)
  --no-display             Don't display video in real-time (headless mode)
  -h, --help               Show help message
```

### Examples

```bash
# Use custom confidence threshold
python congestion_detection.py video.mp4 --confidence 0.5

# Adjust congestion detection time
python congestion_detection.py video.mp4 --congestion-time 5.0

# Only measure the road in the lower half of a 1280x720 video
python congestion_detection.py video.mp4 --roi "0,360 1280,360 1280,720 0,720"

# React faster to changes (noisier)
python congestion_detection.py video.mp4 --window 10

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
- The same measurement gives each vehicle's **speed** in box-heights per second.
- If a vehicle is stopped for longer than `CONGESTION_TIME_SEC` (default: 3 seconds), its box turns red with a `(slow: X.Xs)` label. Moving again resets the timer.

### 5. Traffic Level

Congestion is judged on the road, not per vehicle, the way traffic engineers grade it: by **speed and density together**.

- **Lane region** (`--roi`): only vehicles whose box bottom-centre (where they touch the road) is inside the polygon count. This leaves out cars parked along the curb. Vehicles outside are drawn grey.
- Each frame gives two readings for the region:
  - **Speed**: the median speed of its vehicles.
  - **Occupancy**: the share of the region's area covered by vehicle boxes (overlaps counted once). Unlike a vehicle count, this does not depend on how big the region is.
- Both are **averaged over the last 30 seconds** (`--window`), so a short stop such as a red light does not flip the result, while a sustained jam does.
- The level:
  - **Congested**: average speed below `JAM_SPEED` **and** occupancy at least `JAM_OCCUPANCY`. A single stopped car on an empty road is never a jam.
  - **Slow**: average speed below `SLOW_SPEED`.
  - **Free flow**: anything else, including an empty road.
- The first 5 seconds show `Measuring...` while data builds up.

Speeds have no real-world unit (that would need camera calibration). Because box height means a car's length when seen from above but only its height when seen from the side, the thresholds depend on the camera angle; tune them in `congestion.py` for your camera.

### 6. Visualization and Output

- The script draws bounding boxes and labels for each tracked vehicle on the video frames.
- Green boxes are moving vehicles, red boxes are vehicles stopped for longer than `CONGESTION_TIME_SEC`, grey boxes are outside the lane region (drawn in yellow).
- A banner at the top shows the level (coloured green / orange / red), average speed, occupancy and vehicle count.
- If an output path is specified, the processed video is saved with all annotations.
- Pressing `q` exits the video window (if display is enabled).
- Progress indicators show processing FPS and completion percentage every 30 frames.

---

## Configuration Parameters

You can adjust the following parameters either by modifying constants in the code or via command-line arguments:

### Via Command-Line Arguments (Recommended)

- **`--confidence`**: Confidence threshold for detections (default: 0.3)
- **`--congestion-time`**: Seconds a vehicle must be stopped to be marked slow (default: 3.0)
- **`--imgsz`**: YOLO inference size in pixels (default: 640). Distant vehicles need more, e.g. `--imgsz 1280`, at a large speed cost.
- **`--roi`**: Lane region polygon in pixels (default: whole frame)
- **`--window`**: Seconds of video averaged into the traffic level (default: 30)
- **`--model`**: Path to YOLO model weights (default: yolov8n.pt)

### Via Code Constants

- **`CONGESTION_TIME_SEC`**: Default time threshold for congestion (3 seconds)
- **`CONFIDENCE_THRESHOLD`**: Default confidence threshold (0.3)
- **`MOVEMENT_WINDOW_SEC`** (`congestion.py`): Time window used to measure movement (0.5 seconds)
- **`MOVEMENT_THRESHOLD`** (`congestion.py`): Minimum movement, as a fraction of box height, to count as moving (0.1)
- **`FORGET_AFTER_SEC`** (`congestion.py`): Discard a vehicle's data after it is unseen this long (1 second)
- **`SLOW_SPEED`**, **`JAM_SPEED`** (`congestion.py`): Speed thresholds for Slow and Congested, in box-heights per second
- **`JAM_OCCUPANCY`** (`congestion.py`): Minimum share of the region covered for Congested
- **`VEHICLE_CLASSES`**: COCO class IDs for vehicles [2, 3, 5, 7] (car, motorcycle, bus, truck)

---

## Performance Tips

- **Model Selection**: Use `yolov8n.pt` (nano) for speed, `yolov8m.pt` or `yolov8l.pt` for better accuracy
- **Headless Mode**: Use `--no-display` flag for faster processing on servers without GUI
- **Confidence Threshold**: Increase confidence threshold to reduce false detections and improve speed
- **Video Resolution**: Lower resolution videos process faster but may reduce detection accuracy

---

## Limitations

- **Camera-dependent thresholds.** Speeds are measured relative to box size, so the same real speed reads differently from above, from the side, or head-on. The defaults were tuned on the demo clips; check them against your own camera.
- **Small, distant vehicles.** At the default 640 px inference size, cars only ~40 px long in a 1080p frame are not detected. `--imgsz 1280` or `1920` with a larger model (e.g. `yolov8s.pt`) fixes detection, but is several times slower on CPU, and Deep SORT still loses track of tiny fast vehicles often.
- **Fixed cameras only.** A panning or handheld camera turns camera motion into apparent vehicle speed.

---

## Demo Footage

The demo GIF shows annotated excerpts of these openly licensed clips from Wikimedia Commons:

- [Video Codec Test rush hour 1080p25](https://commons.wikimedia.org/wiki/File:Video_Codec_Test_rush_hour_1080p25.y4m.webm) by Taurus Media Technik, via [Xiph.org](http://media.xiph.org/video/derf/), [CC0](https://creativecommons.org/publicdomain/zero/1.0/). The file reports 1000 FPS; it was re-saved at its real 25 FPS before processing.
- [Motorway A40 - on bridge above the traffic](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm) by Kathinka Engels, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Changed: cropped in time, annotated, converted to GIF.

Commands used (default thresholds and model):

```bash
docker run --rm -v "$PWD:/data" vehicle-congestion-detection /data/rush_hour_25fps.mp4 -o /data/rush_out.mp4
docker run --rm -v "$PWD:/data" vehicle-congestion-detection /data/a40.webm -o /data/a40_out.mp4 --roi "0,640 620,425 870,418 1000,720 0,720"
```
