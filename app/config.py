from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

try:
    import torch
except Exception:  # pragma: no cover - fallback if torch import fails at startup
    torch = None


load_dotenv()
workspace_ultralytics_dir = Path(os.getenv("YOLO_CONFIG_DIR", "data/ultralytics"))
try:
    workspace_ultralytics_dir.mkdir(parents=True, exist_ok=True)
except Exception:
    workspace_ultralytics_dir = Path("/tmp/ultralytics")
    workspace_ultralytics_dir.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(workspace_ultralytics_dir.resolve())


def _parse_source(value: str) -> int | str:
    stripped = value.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def _default_yolo_device() -> str:
    if torch is not None and torch.cuda.is_available():
        return "0"
    return "cpu"


def _resolve_yolo_device(value: str | None) -> str:
    candidate = (value or "auto").strip().lower()
    if candidate in {"", "auto"}:
        return _default_yolo_device()
    return value.strip()


def _profile_defaults(profile: str) -> dict[str, str]:
    normalized = profile.strip().lower()
    if normalized == "speed":
        return {
            "YOLO_MODEL": "weights/yolov8n.pt",
            "YOLO_CONFIDENCE": "0.35",
            "YOLO_IOU": "0.45",
            "YOLO_IMGSZ": "768",
            "MIN_VEHICLE_BOX_AREA": "1200",
        }
    if normalized == "accuracy":
        return {
            "YOLO_MODEL": "weights/yolov8s.pt",
            "YOLO_CONFIDENCE": "0.28",
            "YOLO_IOU": "0.50",
            "YOLO_IMGSZ": "1024",
            "MIN_VEHICLE_BOX_AREA": "900",
        }
    return {
        "YOLO_MODEL": "weights/yolov8s.pt",
        "YOLO_CONFIDENCE": "0.32",
        "YOLO_IOU": "0.48",
        "YOLO_IMGSZ": "896",
        "MIN_VEHICLE_BOX_AREA": "1000",
    }


def _resolve_model_path(value: str) -> str:
    candidate = value.strip()
    path = Path(candidate)
    if path.is_file():
        return candidate
    weights_candidate = Path("weights") / candidate
    if path.parent == Path(".") and weights_candidate.is_file():
        return weights_candidate.as_posix()
    return candidate


def _env_str(key: str, default: str) -> str:
    return os.getenv(key, default)


def _profile_value(key: str) -> str:
    profile = os.getenv("OUTSIDE_PROFILE", "balanced")
    return _profile_defaults(profile)[key]


@dataclass(slots=True)
class Settings:
    outside_profile: str = field(default_factory=lambda: os.getenv("OUTSIDE_PROFILE", "balanced"))
    app_host: str = field(default_factory=lambda: os.getenv("APP_HOST", "127.0.0.1"))
    app_port: int = field(default_factory=lambda: int(os.getenv("APP_PORT", "8000")))
    debug: bool = field(default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true")

    inside_source: int | str = field(default_factory=lambda: _parse_source(os.getenv("INSIDE_SOURCE", "0")))
    outside_source: int | str = field(default_factory=lambda: _parse_source(os.getenv("OUTSIDE_SOURCE", "1")))

    inside_width: int = field(default_factory=lambda: int(os.getenv("INSIDE_WIDTH", "960")))
    inside_height: int = field(default_factory=lambda: int(os.getenv("INSIDE_HEIGHT", "540")))
    outside_width: int = field(default_factory=lambda: int(os.getenv("OUTSIDE_WIDTH", "960")))
    outside_height: int = field(default_factory=lambda: int(os.getenv("OUTSIDE_HEIGHT", "540")))

    yolo_model: str = field(default_factory=lambda: _resolve_model_path(os.getenv("YOLO_MODEL", _profile_value("YOLO_MODEL"))))
    yolo_confidence: float = field(default_factory=lambda: float(os.getenv("YOLO_CONFIDENCE", _profile_value("YOLO_CONFIDENCE"))))
    yolo_iou: float = field(default_factory=lambda: float(os.getenv("YOLO_IOU", _profile_value("YOLO_IOU"))))
    yolo_imgsz: int = field(default_factory=lambda: int(os.getenv("YOLO_IMGSZ", _profile_value("YOLO_IMGSZ"))))
    yolo_tracker: str = field(default_factory=lambda: os.getenv("YOLO_TRACKER", "bytetrack.yaml"))
    min_vehicle_box_area: int = field(default_factory=lambda: int(os.getenv("MIN_VEHICLE_BOX_AREA", _profile_value("MIN_VEHICLE_BOX_AREA"))))
    yolo_device: str = field(default_factory=lambda: _resolve_yolo_device(os.getenv("YOLO_DEVICE", "auto")))
    yolo_half: bool = field(default_factory=lambda: os.getenv("YOLO_HALF", "true").lower() == "true")

    ear_threshold: float = field(default_factory=lambda: float(os.getenv("EAR_THRESHOLD", "0.23")))
    drowsy_consec_frames: int = field(default_factory=lambda: int(os.getenv("DROWSY_CONSEC_FRAMES", "15")))
    yawn_mar_threshold: float = field(default_factory=lambda: float(os.getenv("YAWN_MAR_THRESHOLD", "0.55")))
    yawn_consec_frames: int = field(default_factory=lambda: int(os.getenv("YAWN_CONSEC_FRAMES", "12")))
    head_offset_threshold: float = field(default_factory=lambda: float(os.getenv("HEAD_OFFSET_THRESHOLD", "0.11")))
    distraction_consec_frames: int = field(default_factory=lambda: int(os.getenv("DISTRACTION_CONSEC_FRAMES", "14")))
    inside_smoothing_window: int = field(default_factory=lambda: int(os.getenv("INSIDE_SMOOTHING_WINDOW", "5")))
    face_min_width_ratio: float = field(default_factory=lambda: float(os.getenv("FACE_MIN_WIDTH_RATIO", "0.12")))
    face_min_height_ratio: float = field(default_factory=lambda: float(os.getenv("FACE_MIN_HEIGHT_RATIO", "0.16")))
    baseline_update_rate: float = field(default_factory=lambda: float(os.getenv("BASELINE_UPDATE_RATE", "0.08")))
    ear_dynamic_ratio: float = field(default_factory=lambda: float(os.getenv("EAR_DYNAMIC_RATIO", "0.8")))
    mar_dynamic_ratio: float = field(default_factory=lambda: float(os.getenv("MAR_DYNAMIC_RATIO", "1.35")))
    head_dynamic_margin: float = field(default_factory=lambda: float(os.getenv("HEAD_DYNAMIC_MARGIN", "0.035")))
    pose_balance_threshold: float = field(default_factory=lambda: float(os.getenv("POSE_BALANCE_THRESHOLD", "0.62")))
    extreme_pose_balance_threshold: float = field(default_factory=lambda: float(os.getenv("EXTREME_POSE_BALANCE_THRESHOLD", "0.42")))
    pose_head_offset_bonus: float = field(default_factory=lambda: float(os.getenv("POSE_HEAD_OFFSET_BONUS", "0.05")))
    dominant_eye_weight: float = field(default_factory=lambda: float(os.getenv("DOMINANT_EYE_WEIGHT", "0.72")))
    inside_phone_model: str = field(default_factory=lambda: _resolve_model_path(os.getenv("INSIDE_PHONE_MODEL", "weights/yolov8n.pt")))
    inside_phone_confidence: float = field(default_factory=lambda: float(os.getenv("INSIDE_PHONE_CONFIDENCE", "0.22")))
    inside_phone_imgsz: int = field(default_factory=lambda: int(os.getenv("INSIDE_PHONE_IMGSZ", "640")))
    inside_phone_detection_interval: int = field(default_factory=lambda: int(os.getenv("INSIDE_PHONE_DETECTION_INTERVAL", "3")))
    inside_phone_min_box_area: int = field(default_factory=lambda: int(os.getenv("INSIDE_PHONE_MIN_BOX_AREA", "320")))
    phone_consec_frames: int = field(default_factory=lambda: int(os.getenv("PHONE_CONSEC_FRAMES", "2")))
    seatbelt_detection_enabled: bool = field(default_factory=lambda: os.getenv("SEATBELT_DETECTION_ENABLED", "true").lower() == "true")
    seatbelt_consec_frames: int = field(default_factory=lambda: int(os.getenv("SEATBELT_CONSEC_FRAMES", "3")))
    seatbelt_min_line_length: int = field(default_factory=lambda: int(os.getenv("SEATBELT_MIN_LINE_LENGTH", "50")))
    seatbelt_min_angle: float = field(default_factory=lambda: float(os.getenv("SEATBELT_MIN_ANGLE", "25.0")))
    seatbelt_max_angle: float = field(default_factory=lambda: float(os.getenv("SEATBELT_MAX_ANGLE", "75.0")))
    inside_confidence_floor: float = field(default_factory=lambda: float(os.getenv("INSIDE_CONFIDENCE_FLOOR", "0.18")))
    outside_confidence_floor: float = field(default_factory=lambda: float(os.getenv("OUTSIDE_CONFIDENCE_FLOOR", "0.35")))
    fusion_low_confidence_threshold: float = field(default_factory=lambda: float(os.getenv("FUSION_LOW_CONFIDENCE_THRESHOLD", "0.45")))

    outside_smoothing_window: int = field(default_factory=lambda: int(os.getenv("OUTSIDE_SMOOTHING_WINDOW", "5")))
    min_track_confirmations: int = field(default_factory=lambda: int(os.getenv("MIN_TRACK_CONFIRMATIONS", "2")))
    min_close_box_area_ratio: float = field(default_factory=lambda: float(os.getenv("MIN_CLOSE_BOX_AREA_RATIO", "0.02")))
    edge_ignore_ratio: float = field(default_factory=lambda: float(os.getenv("EDGE_IGNORE_RATIO", "0.015")))
    lane_detection_enabled: bool = field(default_factory=lambda: os.getenv("LANE_DETECTION_ENABLED", "true").lower() == "true")
    lane_drift_threshold: float = field(default_factory=lambda: float(os.getenv("LANE_DRIFT_THRESHOLD", "0.08")))
    rapid_approach_threshold: float = field(default_factory=lambda: float(os.getenv("RAPID_APPROACH_THRESHOLD", "0.15")))
    speed_limit_kmh: float = field(default_factory=lambda: float(os.getenv("SPEED_LIMIT_KMH", "60.0")))
    vru_detection_enabled: bool = field(default_factory=lambda: os.getenv("VRU_DETECTION_ENABLED", "true").lower() == "true")
    ttc_alert_threshold: float = field(default_factory=lambda: float(os.getenv("TTC_ALERT_THRESHOLD", "2.2")))
    traffic_signals_enabled: bool = field(default_factory=lambda: os.getenv("TRAFFIC_SIGNALS_ENABLED", "true").lower() == "true")
    microsleep_detection_enabled: bool = field(default_factory=lambda: os.getenv("MICROSLEEP_DETECTION_ENABLED", "true").lower() == "true")
    drinking_detection_enabled: bool = field(default_factory=lambda: os.getenv("DRINKING_DETECTION_ENABLED", "true").lower() == "true")
    weather_analysis_enabled: bool = field(default_factory=lambda: os.getenv("WEATHER_ANALYSIS_ENABLED", "true").lower() == "true")

    risk_smoothing_window: int = field(default_factory=lambda: int(os.getenv("RISK_SMOOTHING_WINDOW", "6")))
    critical_persistence_frames: int = field(default_factory=lambda: int(os.getenv("CRITICAL_PERSISTENCE_FRAMES", "2")))
    high_persistence_frames: int = field(default_factory=lambda: int(os.getenv("HIGH_PERSISTENCE_FRAMES", "2")))

    high_event_cooldown_sec: int = field(default_factory=lambda: int(os.getenv("HIGH_EVENT_COOLDOWN_SEC", "12")))
    event_snapshots_enabled: bool = field(default_factory=lambda: os.getenv("EVENT_SNAPSHOTS_ENABLED", "false").lower() == "true")
    snapshot_dir: Path = field(default_factory=lambda: Path(os.getenv("SNAPSHOT_DIR", "data/events")))
    db_path: Path = field(default_factory=lambda: Path(os.getenv("DB_PATH", "data/phase1.db")))
    upload_dir: Path = field(default_factory=lambda: Path(os.getenv("UPLOAD_DIR", "data/uploads")))
    # A finite limit is mandatory even if an old .env contains 0.
    upload_max_bytes: int = field(default_factory=lambda: max(1, int(os.getenv("UPLOAD_MAX_BYTES", "536870912"))) if int(os.getenv("UPLOAD_MAX_BYTES", "536870912")) > 0 else 536870912)
    upload_retention_max_files: int = field(default_factory=lambda: max(1, int(os.getenv("UPLOAD_RETENTION_MAX_FILES", "5"))))
    upload_retention_max_bytes: int = field(default_factory=lambda: max(1, int(os.getenv("UPLOAD_RETENTION_MAX_BYTES", str(250 * 1024 * 1024)))))
    snapshot_retention_max_files: int = field(default_factory=lambda: max(10, int(os.getenv("SNAPSHOT_RETENTION_MAX_FILES", "150"))))
    snapshot_jpeg_quality: int = field(default_factory=lambda: max(40, min(95, int(os.getenv("SNAPSHOT_JPEG_QUALITY", "72")))))
    max_stream_connections: int = field(default_factory=lambda: max(2, int(os.getenv("MAX_STREAM_CONNECTIONS", "16"))))
    frame_max_bytes: int = field(default_factory=lambda: 8 * 1024 * 1024)
    feed_stale_seconds: float = field(default_factory=lambda: 3.0)
    recorded_max_skew_seconds: float = field(default_factory=lambda: 0.75)
    upload_validation_frames: int = field(default_factory=lambda: int(os.getenv("UPLOAD_VALIDATION_FRAMES", "4")))
    upload_validation_min_face_ratio: float = field(default_factory=lambda: float(os.getenv("UPLOAD_VALIDATION_MIN_FACE_RATIO", "0.35")))
    upload_validation_min_vehicle_ratio: float = field(default_factory=lambda: float(os.getenv("UPLOAD_VALIDATION_MIN_VEHICLE_RATIO", "0.25")))


settings = Settings()
settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
settings.upload_dir.mkdir(parents=True, exist_ok=True)
