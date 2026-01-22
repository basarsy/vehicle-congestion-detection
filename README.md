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

### Requirements

- Python 3.7+
- OpenCV
- Ultralytics YOLOv8
- deep_sort_realtime

Install dependencies via pip:

```bash
pip install ultralytics opencv-python deep_sort_realtime
```

---

## Usage

### Basic Usage

```bash
# Process video with default settings (defaults to input.mp4)
python carDetection.py

# Specify input video file
python carDetection.py my_video.mp4

# Save output video with annotations
python carDetection.py input.mp4 -o output.mp4

# Process without displaying video (headless mode)
python carDetection.py input.mp4 -o output.mp4 --no-display
```

### Command-Line Arguments

```bash
python carDetection.py [INPUT_VIDEO] [OPTIONS]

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
python carDetection.py video.mp4 --confidence 0.5

# Adjust congestion detection time
python carDetection.py video.mp4 --congestion-time 5.0

# Use different YOLO model (e.g., larger model for better accuracy)
python carDetection.py video.mp4 --model yolov8m.pt

# Full example with all options
python carDetection.py input.mp4 -o output.mp4 --confidence 0.4 --congestion-time 4.0 --no-display
```

---

## How It Works: Step-by-Step Code Explanation

### 1. Initialization

- **YOLOv8 Model:** The script loads a pretrained YOLOv8 model (default: `yolov8n.pt`) from Ultralytics to detect objects in each video frame. The model can be customized via command-line arguments.
- **Deep SORT Tracker:** Deep SORT is initialized to track detected vehicles consistently across frames by associating detections with existing tracked objects.
- **Video Processing:** The input video file is opened with OpenCV for frame-by-frame processing. Error handling ensures the video file exists and can be opened.
- **Tracking Data Structures:** Several dictionaries are initialized to store tracking information:
  - `track_start_times`: Records the timestamp when a vehicle is first detected as potentially congested.
  - `track_y_history`: Stores a short history of vertical positions (y-coordinates) for each vehicle to analyze its movement.
  - `last_seen_frame`: Tracks when each vehicle ID was last seen for memory cleanup.

### 2. Processing Each Video Frame

- The video is read frame-by-frame in a loop.
- Each frame is passed through the YOLOv8 model to detect objects.
- The script filters detections to keep only vehicle classes (car, motorcycle, bus, truck) with confidence above the specified threshold (default: 0.3).
- Bounding boxes and associated info are prepared as detections for Deep SORT.

### 3. Tracking Vehicles

- Deep SORT updates tracks with the new detections, maintaining consistent IDs for each vehicle.
- For each confirmed track, the script calculates the vertical center (`center_y`) of the bounding box.
- The vertical center positions are saved in a history buffer (`track_y_history`) for movement analysis.
- Old tracks that haven't been seen recently are automatically cleaned up to prevent memory leaks.

### 4. Congestion Detection Logic

- The script checks the vertical movement of each vehicle over the last few frames (`Y_HISTORY_LENGTH`).
- A movement threshold (default: 2 pixels) is used to determine if a vehicle is moving or stopped.
- If the vehicle's movement is below the threshold (stopped or moving very slowly), a congestion timer starts.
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
- **`Y_HISTORY_LENGTH`**: Number of frames used to analyze movement (5 frames)
- **`CONFIDENCE_THRESHOLD`**: Default confidence threshold (0.3)
- **`MOVEMENT_THRESHOLD`**: Minimum pixel movement to consider vehicle moving (2 pixels)
- **`VEHICLE_CLASSES`**: COCO class IDs for vehicles [2, 3, 5, 7] (car, motorcycle, bus, truck)

---

## Performance Tips

- **Model Selection**: Use `yolov8n.pt` (nano) for speed, `yolov8m.pt` or `yolov8l.pt` for better accuracy
- **Headless Mode**: Use `--no-display` flag for faster processing on servers without GUI
- **Confidence Threshold**: Increase confidence threshold to reduce false detections and improve speed
- **Video Resolution**: Lower resolution videos process faster but may reduce detection accuracy

