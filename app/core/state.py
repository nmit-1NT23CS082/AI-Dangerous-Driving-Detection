from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class InputState:
    mode: str = "live"
    inside_source: str = "0"
    outside_source: str = "1"
    enabled: bool = False


@dataclass(slots=True)
class PlaybackState:
    inside_name: str = ""
    outside_name: str = ""
    inside_progress: float = 0.0
    outside_progress: float = 0.0
    inside_timestamp_sec: float | None = None
    outside_timestamp_sec: float | None = None
    sync_status: str = "not_recorded"
    duration_sec: float = 0.0
    position_sec: float = 0.0
    speed: float = 1.0
    loop: bool = False
    ended: bool = False


@dataclass(slots=True)
class InsideState:
    available: bool = False
    face_detected: bool = False
    status: str = "Waiting"
    ear: float = 0.0
    mar: float = 0.0
    perclos: float = 0.0
    attention_score: float = 1.0
    head_pose_direction: str = "Unavailable"
    eye_gaze_direction: str = "Forward"
    phone_detected: bool = False
    phone_confidence: float = 0.0
    phone_duration_sec: float = 0.0
    drinking_detected: bool = False
    secondary_distraction: str = "None"
    yawning: bool = False
    distracted: bool = False
    microsleep_detected: bool = False
    head_nod_detected: bool = False
    stress_level: str = "Normal"
    seatbelt_detected: bool = False
    seatbelt_status: str = "Unknown"
    drowsy_frames: int = 0
    yawn_frames: int = 0
    distraction_frames: int = 0
    confidence_note: str = "No frame yet"
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    iris_gaze_ratio: float = 0.5
    ear_normalized: float = 1.0
    ear_velocity: float = 0.0
    baseline_calibrated: bool = False


@dataclass(slots=True)
class OutsideState:
    available: bool = False
    vehicle_count: int = 0
    pedestrian_count: int = 0
    cyclist_count: int = 0
    vru_risk: bool = False
    tracked_count: int = 0
    close_vehicle: bool = False
    close_vehicle_count: int = 0
    proximity_score: float = 0.0
    class_counts: dict[str, int] = field(default_factory=dict)
    traffic_level: str = "Unknown"
    lane_detected: bool = False
    lane_status: str = "Unmarked"
    lane_offset: float = 0.0
    sudden_lane_change: bool = False
    weaving_detected: bool = False
    rapid_approach: bool = False
    approach_rate: float = 0.0
    ttc_seconds: float | None = None
    ttc_warning: bool = False
    relative_speed_estimate: str = "Unavailable"
    speed_estimate_label: str = "Unavailable: uncalibrated"
    estimated_speed_kmh: float | None = None
    speed_limit_kmh: float | None = None
    overspeed_detected: bool = False
    speed_status: str = "UNAVAILABLE"
    traffic_signal: str = "NONE"
    stop_sign_detected: bool = False
    weather_condition: str = "Clear Daylight"
    aggressive_driving_score: int = 0
    aggressive_driving_detected: bool = False
    vru_trajectory_intersect: bool = False
    traffic_light_color: str = "UNKNOWN"
    environmental_quality_score: float = 1.0
    confidence_note: str = "No frame yet"


@dataclass(slots=True)
class FusedState:
    level: str = "Unavailable"
    score: int = 0
    category: str = "Incomplete Monitoring"
    confidence: float = 0.0
    ttc_headroom_sec: float | None = None
    primary_hazard: str = "None"
    secondary_hazard: str = "None"
    reasons: list[str] = field(default_factory=lambda: ["System starting"])
    driver_risk: int = 0
    road_risk: int = 0
    synergy_risk: int = 0


@dataclass(slots=True)
class SystemState:
    input: InputState = field(default_factory=InputState)
    playback: PlaybackState = field(default_factory=PlaybackState)
    inside: InsideState = field(default_factory=InsideState)
    outside: OutsideState = field(default_factory=OutsideState)
    fused: FusedState = field(default_factory=FusedState)
    inside_fps: float = 0.0
    outside_fps: float = 0.0
    started: bool = False

    def to_dict(self) -> dict:
        return asdict(self)
