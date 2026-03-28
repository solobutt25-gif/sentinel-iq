# SENTINEL IQ

AI-powered footfall analytics with real-time facial recognition and attendance tracking.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![YOLO](https://img.shields.io/badge/YOLO-v11%2Fv26-green)
![InsightFace](https://img.shields.io/badge/InsightFace-ArcFace-orange)
![CUDA](https://img.shields.io/badge/CUDA-Required-red)

## What It Does

- **Real-time person detection & tracking** using YOLO with ByteTrack persistent ID tracking
- **Facial recognition & attendance** using InsightFace (ArcFace embeddings, 99.8% LFW accuracy)
- **Zone-based dwell analytics** — configurable monitoring zone with entry/exit tracking
- **Live enrollment** — press E to enroll new faces directly from the camera feed
- **Dashboard UI** — 1920x1200 fullscreen display with live analytics, hourly charts, dwell distribution, visit logs, and attendance panel

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| Person Detection | YOLO (ultralytics) | Detect and segment people in video frames |
| Object Tracking | ByteTrack | Persistent ID assignment across frames/occlusions |
| Face Recognition | InsightFace (buffalo_l / ArcFace) | 512-dim face embeddings for identity matching |
| Face Matching | Cosine similarity | Compare embeddings against enrolled face database |
| GPU Inference | PyTorch + CUDA | YOLO runs on GPU for real-time performance |
| Face Inference | ONNX Runtime | InsightFace runs on ONNX (separate from PyTorch) |
| Camera Handling | OpenCV + V4L2 | Threaded camera reader prevents buffer timeout |
| UI Rendering | OpenCV HighGUI | Fullscreen dashboard with mouse interaction |
| Data Storage | CSV | Session logs, attendance records |
| Face Database | Pickle (numpy arrays) | Cached face embeddings for fast matching |

## Models

| Model | File | Size | Purpose |
|---|---|---|---|
| YOLO26s-seg | `yolo26s-seg.pt` | 23 MB | Person detection + segmentation (default) |
| YOLO11m-seg | `yolo11m-seg.pt` | 44 MB | Higher accuracy alternative (optional) |
| YOLO11n | `yolo11n.pt` | 5.4 MB | Lightweight alternative |
| InsightFace buffalo_l | Auto-downloaded | 280 MB | Face detection + recognition (5 sub-models) |

The InsightFace `buffalo_l` model pack includes:
- `det_10g.onnx` — SCRFD face detection (10 GFlops)
- `w600k_r50.onnx` — ArcFace recognition (trained on 600K identities)
- `1k3d68.onnx` — 3D face alignment (68 landmarks)
- `2d106det.onnx` — 2D face alignment (106 landmarks)
- `genderage.onnx` — Gender and age estimation

## Architecture

```
Camera Feed ──> CamThread (background) ──> Latest Frame
                                              │
                                              ▼
                                    YOLO Detection + ByteTrack
                                              │
                                              ▼
                                    ZoneTracker (dwell timing)
                                              │
                                    ┌─────────┴─────────┐
                                    ▼                   ▼
                            Face Recognition      Zone Analytics
                            (background thread)   (CSV + Timeline)
                                    │                   │
                                    ▼                   ▼
                            AttendanceLog         Analytics Panel
                                    │                   │
                                    └─────────┬─────────┘
                                              ▼
                                    OpenCV Dashboard (1920x1200)
```

**Key design decisions:**
- Face recognition runs in a **background thread** to avoid blocking the main loop
- Camera uses a **threaded reader** (`CamThread`) with lock-free frame swap to prevent V4L2 buffer timeout
- Face matching uses **vectorized cosine similarity** (numpy matrix multiply) for O(1) scaling
- Embeddings are **averaged and normalized** across multiple enrollment photos per person

## Installation

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support
- USB webcam or RTSP camera

### Install

```bash
git clone https://github.com/solobutt25-gif/sentinel-iq.git
cd sentinel-iq

# Create virtual environment
python3 -m venv ~/.venv
source ~/.venv/bin/activate

# Install dependencies
pip install torch torchvision ultralytics opencv-python insightface onnxruntime

# Run the installer
bash install.sh
```

### Download Models

Place YOLO models in the `models/` directory. The default `yolo26s-seg.pt` is included.
InsightFace models auto-download to `~/.insightface/models/buffalo_l/` on first run.

## Usage

```bash
# Launch with default camera
sentineliq

# Specify camera source
sentineliq --source /dev/video0
sentineliq --source rtsp://192.168.1.100:554/stream
sentineliq --source recording.mp4

# Use a different YOLO model
sentineliq --model models/yolo11m-seg.pt

# Disable facial recognition
sentineliq --no-face

# Adjust face recognition threshold (0.0 - 1.0)
sentineliq --face-threshold 0.50

# Rebuild face database from photos and exit
sentineliq --enroll
```

### Keyboard Shortcuts

| Key | Action |
|---|---|
| **E** | Enroll a new face (or click ENROLL FACE button) |
| **R** | Reset session (clear all counters) |
| **Q** / **Esc** | Quit |

### Face Enrollment

**Option A — Live (recommended):**
1. Stand in front of the camera
2. Press **E** or click **ENROLL FACE**
3. Type the person's name, press **Enter**
4. Repeat with different angles (3-5 times per person)

**Option B — Photo folder:**
```
faces/
├── John_Smith/
│   ├── front.jpg
│   ├── left.jpg
│   └── glasses.jpg
├── Jane_Doe/
│   └── photo1.jpg
```
Place photos and restart — database rebuilds automatically.

### Enrollment Tips

- **3-5 photos per person** with varied angles and lighting
- Use the **same name** each time to add more photos for one person
- Embeddings are **averaged automatically** for better accuracy
- Works with **unlimited people** (10,000+ with <5ms search time)

## Configuration

All settings via environment variables:

| Variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `models/yolo26s-seg.pt` | YOLO model path |
| `FACES_DIR` | `faces/` | Face enrollment photos directory |
| `FACE_THRESHOLD` | `0.45` | Face recognition confidence (0.0-1.0) |
| `FACE_RECHECK` | `30` | Frames between face recognition attempts |
| `DWELL_SECS` | `20` | Seconds in zone to count as a visit |
| `MIN_DWELL_SECS` | `2` | Minimum dwell to register |
| `CONF` | `0.40` | YOLO detection confidence |
| `IMG_SIZE` | `960` | YOLO inference resolution |
| `CAM_W` / `CAM_H` | `1280` / `720` | Camera resolution |
| `ZONE_X1,Y1,X2,Y2` | `0.20,0.10,0.80,0.90` | Zone boundaries (fractions) |

## Output Files

| File | Location | Content |
|---|---|---|
| Session log | `logs/session_YYYY-MM-DD.csv` | Per-visit records (entry, exit, dwell, person name) |
| Attendance | `logs/attendance_YYYY-MM-DD.csv` | Daily attendance (first seen, last seen, visit count) |
| App log | `logs/sentineliq.log` | Runtime log with detection and recognition events |
| Face DB | `faces/face_db.pkl` | Cached face embeddings (auto-rebuilt if photos change) |

## Dashboard Layout

```
┌─────────────────────────────────┬──────────────────────┐
│          SENTINEL IQ     LIVE   │      ANALYTICS       │
├─────────────────────────────────┤ VISITORS│AVG│STATUS│# │
│                                 │ LONGEST│SHORT│BUSIEST │
│                                 ├──────────────────────┤
│       Live Camera Feed          │   ATTENDANCE LOG     │
│     with detection overlays,    ├──────────────────────┤
│     segmentation masks,         │   HOURLY FOOTFALL    │
│     name labels, and            │   [bar chart]        │
│     dwell progress arcs         ├──────────────────────┤
│                                 │  DWELL DISTRIBUTION  │
│     [draggable zone corners]    ├──────────────────────┤
│                                 │     VISIT LOG        │
│                                 │  Name│Entry│Dwell│...│
│                                 │                      │
├─────────────────────────────────┤  [ENROLL] [RESET]    │
└─────────────────────────────────┴──────────────────────┘
```

## How It Works

### Person Detection
YOLO processes each frame to detect people (COCO class 0). ByteTrack assigns persistent IDs across frames, handling occlusions and re-appearances.

### Zone Tracking
A configurable rectangular zone (drag corners to resize) monitors dwell time. When a person's bounding box overlaps the zone by 50%+, their timer starts. After the configured threshold (default 20s), they're counted.

### Face Recognition
Every 30 frames, unrecognized tracked persons get their face checked:
1. Crop the person region from the frame
2. Run InsightFace detection (SCRFD) to find the face
3. Extract 512-dimensional ArcFace embedding
4. Compare against all enrolled embeddings via cosine similarity
5. If similarity > threshold (default 0.45), assign the identity

Recognition runs in a **background thread** so it never blocks the camera or display.

### Camera Stability
The `CamThread` class reads frames continuously in a background thread using a lock-free atomic reference swap. This prevents V4L2 buffer timeout on cameras (like Dell webcams) that disconnect if frames aren't read fast enough during GPU inference.

## License

MIT
