# Dual-Stream Intelligent Driving Safety System

A research prototype that analyzes **inside-cabin** and **outside-road** video using heuristic temporal fusion. It has not been validated for real-world driving and must not be used as a driving-safety system.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Inputs ["Dual Video Ingestion"]
        IN_CAM["Inside Stream\n(Cabin / Selfie Webcam)"]
        OUT_CAM["Outside Stream\n(Road / Dashcam / Rear)"]
    end

    subgraph Perception ["Vision Perception Models"]
        MP["MediaPipe FaceMesh & Iris\n• EAR (Eye Aspect Ratio)\n• MAR (Mouth Aspect Ratio)\n• PERCLOS & Microsleep\n• Head Pose & Eye Gaze\n• Phone & Drinking Cues"]
        YOLO["YOLOv8 + ByteTrack Tracker\n• Vehicles, Pedestrians, Cyclists (VRU)\n• Proximity & box-area growth\n• Lane Departure & Weaving\n• Speed and TTC unavailable"]
    end

    subgraph Fusion ["Temporal Risk Engine"]
        FUSION["Confidence-Aware Fusion Engine\n• Smoothing Window & Persistence\n• Multi-Risk Compound Escalation\n• Severity: Low / Medium / High / Critical"]
    end

    subgraph Storage ["Audit Storage & Analytics"]
        DB[("SQLite EventStore\n• Incident Snapshots\n• Root-Cause Reasons\n• Acknowledgment Audit")]
    end

    subgraph Interfaces ["User Interfaces"]
        HUD["Desktop Live Dashboard\n(MJPEG Stream + Telemetry HUD)"]
        PWA["Mobile PWA Companion\n(In-Car Camera Feeds)"]
        ANALYTICS["System Analytics\n(Risk Distribution & Trend SVG)"]
        INCIDENTS["Incident Log & Review\n(Audit Snapshots & CSV Export)"]
    end

    IN_CAM --> MP
    OUT_CAM --> YOLO
    MP --> FUSION
    YOLO --> FUSION
    FUSION --> DB
    FUSION --> HUD
    FUSION --> PWA
    DB --> ANALYTICS
    DB --> INCIDENTS
```

---

## Key Features

- **Driver State Monitoring**: Real-time detection of microsleeps, prolonged eye closure (PERCLOS), yawning, head nod episodes, distraction (glances away from road), handheld phone usage, and unfastened seatbelts.
- **Road Hazard Research**: ByteTrack vehicle detections, pedestrian/cyclist proximity cues and uncalibrated box-area growth per second. Absolute speed, overspeed, TTC and reaction-time headroom are unavailable.
- **Compound Multi-Risk Fusion**: Intelligently correlates cabin hazards with external road threats (e.g., driver looking at phone while front car is braking immediately escalates to Critical risk).
- **Live Streaming**: Multipart MJPEG with automated browser frame ingestion. Processing latency varies with hardware.
- **Audit Storage & Analytics**: SQLite persistence storing incident metadata, inside/outside evidence snapshots, operator acknowledgments, and CSV export.
- **Cross-Platform Responsive Web Interfaces**:
  - **Live Command Dashboard**: `/` (Dual video panels, live gauges, input controls)
  - **In-Car Mobile PWA**: `/mobile` (Optimized for smartphones mounted in vehicle)
  - **Risk Analytics**: `/analytics` (Distribution charts, category breakdown, score trends)
  - **Incident Review**: `/incidents` (Filterable incident table, snapshot modals, acknowledgment actions)

---

## Quick Start

### Prerequisites
- Windows 10/11 or Linux
- Python 3.11 (`.venv` virtual environment recommended)
- Webcams (or recorded MP4/AVI videos for evaluation)

### Running Locally
To launch the server with automated virtual environment check:
```powershell
.\start_project.bat
```
Or with PowerShell:
```powershell
.\scripts\start_project.ps1
```
Or manually via Uvicorn:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-proxy-headers
```
Open your browser at **`http://localhost:8000`**.

### Local-only access
The app rejects non-loopback, proxy-forwarded, unexpected Host and cross-origin requests. Do not expose it through a tunnel or a public deployment; it has no user authentication and local processes remain trusted. The mobile interface can be opened at `http://127.0.0.1:8000/mobile` on this PC. Uploads are limited to 512 MiB by default (`UPLOAD_MAX_BYTES`, a positive integer). Incident storage errors appear in the dashboard and `/api/health`. Fusion confidence is a heuristic coverage indicator, not measured model accuracy.

Recorded files use a shared clock and may skip frames to catch up. Playback ends separately at each file's end, and observations with excessive lag or timestamp skew are excluded from fusion. Matching relative timestamps do not prove the videos were recorded at the same time.

### Camera-health demo and privacy
Obvious whole-frame darkness/possible obstruction, strong overexposure and severe blur/low texture cause that feed to become unavailable; its dependent observations are suppressed. Dashboard indicators show the heuristic reason. These thresholds are uncalibrated: a clear sky or dark scene may be flagged, and partial obstruction or unseen hazards may be missed. An `ok` indicator does not establish safety.

In **Incidents**, open **Why this alert? Metadata replay** and press Play. It shows up to 24 roughly one-second samples preceding the saved alert, plus the alert sample: timestamps, risk reasons, image-quality reasons and, for recordings, relative clip times. It does not save video. New incident snapshots default off (`EVENT_SNAPSHOTS_ENABLED=false`); setting it true explicitly enables sensitive still images. Existing snapshots are not deleted. Event metadata itself can be sensitive, and videos deliberately uploaded through the UI remain on disk. This local prototype has no consent workflow, retention controls, authenticated remote access, or encryption at rest; do not expose it publicly.

### Labeled replay benchmark
`benchmark_replay.py` evaluates both recorded feeds offline without opening the incident database. Create a JSON manifest using the structure below; the names and times are **illustrative only**, not annotations of the supplied footage. Paths are relative to the manifest. Replace them with authorized videos and independently reviewed labels; mark `exhaustive` true only when all alert-worthy events were labeled. Use `synthetic` for artificial examples; declaring `independent` does not itself verify the data.

```json
{
  "label_source": "synthetic",
  "clips": [{
    "inside_video": "inside.mp4",
    "outside_video": "outside.mp4",
    "condition": "illustrative_condition",
    "exhaustive": false,
    "events": [{"start_sec": 1.0, "end_sec": 2.0}]
  }]
}
```

Run `.\.venv\Scripts\python.exe scripts/benchmark_replay.py --manifest PATH_TO_MANIFEST.json --sample-hz 2`. It prints JSON; add `--output NEW_REPORT.json` to write a new file without overwriting an existing one. For each condition it reports event hits/misses, video-time alert latency and, only for exhaustive labels, false alert onsets per total clip hour (including degraded periods). Matching is one alert onset per labeled half-open interval; repeat onsets inside an event are duplicates, and alerts that started before an event are not credited. Sampling and skipped frames affect results. Processing time per sample is reported separately and is not added to video-time alert latency. The report records code/model/video hashes and selected configuration. Clips are assumed synchronized; validate alignment independently.

Synthetic checks measure code behavior, not real-world accuracy. Independent person/trip-disjoint labeled data, privacy review, calibration, confidence intervals, representative adverse-condition evaluation, simulator and closed-track studies, and a safety case remain necessary. Never rely on this prototype while driving.

---

## Project Structure

```text
AI-Dangerous-Driving-Detection/
├── app/
│   ├── core/
│   │   ├── feed_health.py         # Per-frame brightness/glare/blur quality gate
│   │   └── state.py               # InsideState, OutsideState, FusedState dataclasses
│   ├── fusion/
│   │   └── risk_engine.py         # Temporal multi-risk assessment & escalation
│   ├── models/
│   │   ├── inside_monitor.py      # MediaPipe driver fatigue/distraction analyzer
│   │   └── outside_monitor.py     # YOLOv8 + ByteTrack road hazard analyzer
│   ├── services/
│   │   └── system_service.py      # DualStreamService lifecycle, streaming & ingestion
│   ├── static/
│   │   ├── index.html / app.js    # Desktop Live HUD interface
│   │   ├── analytics.html / js    # Statistical risk charts & trend analytics
│   │   ├── incidents.html / js    # Audit incident log with snapshot viewer
│   │   └── mobile/                # Mobile PWA companion (manifest, sw.js, camera view)
│   ├── storage/
│   │   └── event_store.py         # SQLite persistence, snapshot saving, CSV export
│   ├── config.py                  # Pydantic system settings & environment loader
│   └── main.py                    # FastAPI application routes & streaming endpoints
├── data/
│   └── test_assets/               # Demo MP4 pair and compact AVI sample clips
├── scripts/
│   ├── benchmark_replay.py        # Offline dual-video replay benchmark
│   ├── evaluate.py                # 11-scenario benchmark evaluation script
│   └── start_project.ps1          # PowerShell automated setup & server launcher
├── tests/
│   ├── __init__.py
│   ├── test_phase1_demo.py        # Feed health, timeline privacy & replay tests
│   ├── test_phase_upgrades.py     # Playback, warmup, upload & UX upgrade tests
│   ├── test_safety_regressions.py # Safety & concurrency regression tests
│   └── test_system_integrity.py   # Comprehensive 34-check system integrity suite
├── Dockerfile                     # Container image definition
├── README.md                      # Project documentation
├── render.yaml                    # Render deployment configuration
├── requirements.txt               # Python package dependencies
└── start_project.bat              # 1-click Windows launcher
```

Runtime directories (`data/uploads/`, `data/events/`, `data/ultralytics/`, `data/phase1.db`), downloaded model weights (`weights/`), and generated/local reports (`docs/`, `submission_reports/`) are created locally and excluded from Git.

---

## Verification & Evaluation

Run the automated verification suites (using the project `.venv` Python 3.11 interpreter):
```powershell
.\.venv\Scripts\python.exe tests/test_system_integrity.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
The suites use temporary incident storage; they do not modify the existing event database. Results vary by environment.

Run the multi-hazard scenario evaluation suite:
```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py
```
These are hand-authored simulated fusion cases, not real-footage accuracy or feature-validation results. The evaluation script writes `docs/EVALUATION_REPORT.md` locally (ignored by Git).
