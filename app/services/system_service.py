from __future__ import annotations

import sys
from collections import deque
from datetime import datetime, timezone
import hashlib
import io
import json
import logging
import math
from types import SimpleNamespace
import threading
import time
import uuid
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Generator

import cv2
import numpy as np
from starlette.concurrency import run_in_threadpool

from app.config import Settings, _profile_defaults, _resolve_model_path
from app.core.feed_health import FeedHealth, assess_frame, assess_frame_with_features
from app.core.state import InputState, InsideState, OutsideState, SystemState
from app.fusion.risk_engine import RiskEngine
from app.models.inside_monitor import InsideMonitor
from app.models.outside_monitor import OutsideMonitor, VEHICLE_CLASS_IDS
from app.storage.event_store import EventStore

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_MAX_VALIDATION_CACHE = 64
logger = logging.getLogger(__name__)


class _LatestCapture:
    """Asynchronous latest-frame reader that drops stale buffered frames for live/RTSP captures."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._closed = False
        self._latest_ok = False
        self._latest_frame: np.ndarray | None = None
        self._seq = 0
        self._last_read_seq = 0
        self._thread = threading.Thread(target=self._grab_loop, name="live-cap-grabber", daemon=True)
        self._thread.start()

    def _grab_loop(self) -> None:
        consecutive_failures = 0
        while not self._closed:
            try:
                ok, frame = self._cap.read()
            except Exception:
                ok, frame = False, None
            if self._closed:
                break
            if ok and frame is not None:
                consecutive_failures = 0
                with self._cond:
                    self._latest_ok = True
                    self._latest_frame = frame
                    self._seq += 1
                    self._cond.notify_all()
            else:
                consecutive_failures += 1
                if consecutive_failures >= 25:
                    with self._cond:
                        self._latest_ok = False
                        self._latest_frame = None
                        self._seq += 1
                        self._cond.notify_all()
                    break
                time.sleep(0.015)

    def isOpened(self) -> bool:
        return (not self._closed) and bool(self._cap.isOpened())

    def get(self, prop_id: int) -> float:
        return self._cap.get(prop_id)

    def set(self, prop_id: int, value: float) -> bool:
        return self._cap.set(prop_id, value)

    def grab(self) -> bool:
        return not self._closed and self._latest_ok

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            return self._latest_ok, self._latest_frame

    def read(self, timeout: float = 0.5) -> tuple[bool, np.ndarray | None]:
        with self._cond:
            if self._closed:
                return False, None
            if self._seq == self._last_read_seq:
                self._cond.wait(timeout=timeout)
            self._last_read_seq = self._seq
            return self._latest_ok, self._latest_frame

    def release(self) -> None:
        self._closed = True
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        try:
            self._cap.release()
        except Exception:
            pass


class DualStreamService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state = SystemState(
            input=InputState(
                mode="live",
                inside_source=str(settings.inside_source),
                outside_source=str(settings.outside_source),
                enabled=True,
            )
        )
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._inside_frame = self._placeholder_frame("Inside stream starting")
        self._outside_frame = self._placeholder_frame("Outside stream starting")
        
        # Pre-encoded JPEG cache and tracking for low-latency live streaming
        self._encoded_jpegs: dict[str, bytes] = {}
        self._encoded_frame_ids = {"inside": -1, "outside": -1}
        self._frame_ids = {"inside": 0, "outside": 0}
        self._stream_viewers = {"inside": 0, "outside": 0}
        self._last_client_frame_time = {"inside": 0.0, "outside": 0.0}
        now_pc = time.perf_counter()
        self._client_fps_state: dict[str, list] = {
            "inside": [0, now_pc, 0.0],
            "outside": [0, now_pc, 0.0],
        }
        self._cache_initial_frames()

        self._risk_engine = RiskEngine(settings)
        self._inside_monitor = InsideMonitor(settings)
        self._outside_monitor = OutsideMonitor(settings)
        self._inside_infer_lock = threading.Lock()
        self._outside_infer_lock = threading.Lock()
        self._inside_warmed = False
        self._outside_warmed = False
        self._event_store = EventStore(settings)
        self._threads: list[threading.Thread] = []
        self._source_versions = {"inside": 0, "outside": 0}
        self._seek_versions = {"inside": 0, "outside": 0}
        self._config_version = 0
        self._ended_streams = {"inside": False, "outside": False}
        self._frame_times = {"inside": 0.0, "outside": 0.0}
        self._media_times = {"inside": None, "outside": None}
        self._recorded_durations = {"inside": None, "outside": None}
        self._playback_started_at = time.perf_counter()
        self._playback_offset = 0.0
        self._playback_speed = 1.0
        self._playback_loop = False
        self._last_availability = None
        self._feed_health = {name: FeedHealth("unavailable", "No frame yet").to_dict() for name in ("inside", "outside")}
        self._degraded_latched = {"inside": False, "outside": False}
        self._replay_buffer = deque(maxlen=24)
        self._last_replay_sample = 0.0
        self._pending_uploaded_sources = {"inside": "", "outside": ""}
        self._recorded_validation = self._empty_validation_bundle()
        self._validation_cache: dict[str, dict] = {}
        self._media_meta_cache: dict[str, dict] = {}
        self._upload_hash_index: dict[str, str] = {}
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self._load_upload_hash_index()

    def register_stream_viewer(self, stream_name: str, delta: int) -> None:
        if stream_name not in {"inside", "outside"}:
            return
        with self._frame_cond:
            current = self._stream_viewers.get(stream_name, 0)
            self._stream_viewers[stream_name] = max(0, current + int(delta))
            self._frame_cond.notify_all()

    @staticmethod
    def _downscale_if_oversized(frame: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= max_width and h <= max_height:
            return frame
        scale = min(max_width / float(w), max_height / float(h))
        new_w = max(2, int(round(w * scale)))
        new_h = max(2, int(round(h * scale)))
        interp = cv2.INTER_LINEAR if w >= 1920 else cv2.INTER_AREA
        return cv2.resize(frame, (new_w, new_h), interpolation=interp)

    @staticmethod
    def _encode_preview_jpeg(frame: np.ndarray, max_width: int = 768, quality: int = 72) -> tuple[bool, bytes]:
        if frame is None:
            return False, b""
        target = frame
        h, w = frame.shape[:2]
        if w > max_width:
            scaled_h = max(2, int(round(h * (max_width / float(w)))))
            target = cv2.resize(frame, (max_width, scaled_h), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", target, [int(cv2.IMWRITE_JPEG_QUALITY), max(40, min(95, quality))])
        return (True, enc.tobytes()) if ok else (False, b"")

    def _ensure_stream_tracking_locked(self) -> None:
        if not hasattr(self, "_encoded_frame_ids"):
            self._encoded_frame_ids = {"inside": -1, "outside": -1}
        if not hasattr(self, "_stream_viewers"):
            self._stream_viewers = {"inside": 0, "outside": 0}
        if not hasattr(self, "_seek_versions"):
            self._seek_versions = {"inside": 0, "outside": 0}

    def _push_waiting_placeholders_locked(self, inside_msg: str = "Inside stream waiting", outside_msg: str = "Outside stream waiting") -> None:
        self._ensure_stream_tracking_locked()
        self._inside_frame = self._placeholder_frame(inside_msg)
        self._outside_frame = self._placeholder_frame(outside_msg)
        self._frame_ids["inside"] += 1
        self._frame_ids["outside"] += 1
        ok_in, enc_in = self._encode_preview_jpeg(self._inside_frame)
        if ok_in:
            self._encoded_jpegs["inside"] = enc_in
            self._encoded_frame_ids["inside"] = self._frame_ids["inside"]
        ok_out, enc_out = self._encode_preview_jpeg(self._outside_frame)
        if ok_out:
            self._encoded_jpegs["outside"] = enc_out
            self._encoded_frame_ids["outside"] = self._frame_ids["outside"]

    def _cache_initial_frames(self) -> None:
        ok_in, enc_in = self._encode_preview_jpeg(self._inside_frame)
        if ok_in:
            self._encoded_jpegs["inside"] = enc_in
            self._encoded_frame_ids["inside"] = self._frame_ids["inside"]
        ok_out, enc_out = self._encode_preview_jpeg(self._outside_frame)
        if ok_out:
            self._encoded_jpegs["outside"] = enc_out
            self._encoded_frame_ids["outside"] = self._frame_ids["outside"]

    def start(self) -> None:
        if self.state.started:
            return
        if any(thread.is_alive() for thread in self._threads):
            raise RuntimeError("Previous capture threads have not stopped")
        self._event_store.start_accepting()
        self.state.started = True
        self._stop_event.clear()
        with self._lock:
            self.state.input.enabled = True
        self._threads = [
            threading.Thread(target=self._inside_loop, name="inside-loop", daemon=True),
            threading.Thread(target=self._outside_loop, name="outside-loop", daemon=True),
            threading.Thread(target=self._freshness_loop, name="freshness-watchdog", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        for thread in self._threads:
            thread.join(timeout=15.0)
        self._threads = [thread for thread in self._threads if thread.is_alive()]
        if self._threads:
            self._event_store._record_failure("Capture threads did not stop before shutdown")
        self._event_store.flush_and_stop(timeout=15.0)
        self.state.started = False

    def _effective_states_locked(self):
        now = time.perf_counter()
        inside, outside = self.state.inside, self.state.outside
        for name in ("inside", "outside"):
            value = inside if name == "inside" else outside
            expired = value.available and (not self._frame_times[name] or now - self._frame_times[name] > self.settings.feed_stale_seconds)
            duration = self._recorded_durations[name]
            speed = getattr(self, "_playback_speed", 1.0)
            if self.state.input.mode == "recorded" and duration is not None and self.state.input.enabled:
                expired = expired or (now - self._playback_started_at) * speed >= duration
            if expired:
                if name == "inside":
                    inside = InsideState(available=False, status="Unavailable", confidence_note="Feed stale or recording ended")
                else:
                    outside = OutsideState(available=False, traffic_level="Unavailable", confidence_note="Feed stale or recording ended")
        a, b = self._media_times["inside"], self._media_times["outside"]
        if self.state.input.mode == "recorded" and inside.available and outside.available and a is not None and b is not None and abs(a - b) > self.settings.recorded_max_skew_seconds:
            if a < b:
                inside = InsideState(available=False, status="Unavailable", confidence_note="Recorded feed out of sync")
            else:
                outside = OutsideState(available=False, traffic_level="Unavailable", confidence_note="Recorded feed out of sync")
        return inside, outside

    def _health_for_states_locked(self, inside, outside) -> dict:
        result = {}
        for name, state in (("inside", inside), ("outside", outside)):
            quality = dict(self._feed_health[name])
            if not state.available and quality["status"] == "ok":
                quality = FeedHealth("unavailable", state.confidence_note).to_dict()
            result[name] = quality
        return result

    def _analyze_quality_checked(self, stream_name, frame, timestamp, draw_annotations: bool = True):
        health, _, mean_lum, lap_var = assess_frame_with_features(frame)
        monitor = self._inside_monitor if stream_name == "inside" else self._outside_monitor
        if health.status != "ok":
            if not self._degraded_latched[stream_name]:
                monitor.reset()
            self._degraded_latched[stream_name] = True
            if draw_annotations:
                shown = frame.copy()
                cv2.putText(shown, "MONITORING UNAVAILABLE: " + health.reason, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            else:
                shown = frame
            state = (InsideState(available=False, status="Unavailable", confidence_note=health.reason)
                     if stream_name == "inside" else OutsideState(available=False, traffic_level="Unavailable", confidence_note=health.reason))
            return SimpleNamespace(state=state, frame=shown), health
        self._degraded_latched[stream_name] = False
        kwargs: dict[str, object] = {"timestamp": timestamp}
        if getattr(monitor, "_accepts_draw_annotations", False):
            kwargs["draw_annotations"] = draw_annotations
        if stream_name == "outside" and getattr(monitor, "_accepts_env_metrics", False):
            kwargs["env_metrics"] = (mean_lum, lap_var)
        return monitor.analyze(frame, **kwargs), health

    def _freshness_loop(self) -> None:
        while not self._stop_event.wait(0.25):
            with self._lock:
                inside, outside = self._effective_states_locked()
                availability = (inside.available, outside.available)
                if availability != self._last_availability:
                    self._update_fused_state_locked()

    def get_state(self) -> dict:
        with self._lock:
            inside, outside = self._effective_states_locked()
            if (inside.available, outside.available) != self._last_availability:
                self._update_fused_state_locked()
            raw = self.state.to_dict()
            raw["inside"], raw["outside"] = asdict(inside), asdict(outside)
            raw["feed_health"] = self._health_for_states_locked(inside, outside)
            raw["storage"] = self._event_store.status()
            return raw

    def get_monitoring_stamp(self) -> tuple[int, int, int, int, bool, tuple[bool, bool] | None]:
        with self._lock:
            return (
                self._frame_ids.get("inside", 0),
                self._frame_ids.get("outside", 0),
                self._config_version,
                self._event_store.version,
                self.state.input.enabled,
                self._last_availability,
            )

    def get_monitoring_snapshot(self) -> dict:
        with self._lock:
            inside, outside = self._effective_states_locked()
            if (inside.available, outside.available) != self._last_availability:
                self._update_fused_state_locked()
            raw = self.state.to_dict()
            raw["inside"], raw["outside"] = asdict(inside), asdict(outside)
            raw["feed_health"] = self._health_for_states_locked(inside, outside)
            raw["storage"] = self._event_store.status()
            fused = self.state.fused
            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            
            alerts = []
            if fused.level in {"High", "Critical"}:
                alerts.append({
                    "type": fused.category,
                    "severity": fused.level.upper(),
                    "message": fused.reasons[0] if fused.reasons else "Elevated risk condition detected",
                    "score": fused.score,
                    "timestamp": now_iso,
                })
            
            return {
                "type": "monitoring_update",
                "timestamp": now_iso,
                "driver": {
                    "state": inside.status.upper(),
                    "available": inside.available,
                    "face_detected": inside.face_detected,
                    "eye_state": ("CLOSED" if inside.ear < self.settings.ear_threshold else "OPEN") if inside.available and inside.face_detected else "UNAVAILABLE",
                    "head_orientation": inside.head_pose_direction.upper(),
                    "eye_gaze": inside.eye_gaze_direction.upper(),
                    "microsleep": inside.microsleep_detected,
                    "drinking": inside.drinking_detected,
                    "stress_level": inside.stress_level.upper(),
                    "yawning": inside.yawning,
                    "phone_detected": inside.phone_detected,
                    "phone_duration_sec": round(inside.phone_duration_sec, 1),
                    "seatbelt_status": inside.seatbelt_status,
                    "ear": round(inside.ear, 3),
                    "mar": round(inside.mar, 3),
                    "perclos": round(inside.perclos, 1),
                    "attention_score": round(inside.attention_score, 2),
                },
                "road": {
                    "available": outside.available,
                    "vehicle_count": outside.vehicle_count,
                    "pedestrian_count": outside.pedestrian_count,
                    "cyclist_count": outside.cyclist_count,
                    "vru_risk": outside.vru_risk,
                    "traffic_density": outside.traffic_level.upper(),
                    "lane_status": outside.lane_status.upper(),
                    "speed_status": outside.speed_status,
                    "estimated_speed_kmh": outside.estimated_speed_kmh,
                    "speed_limit_kmh": outside.speed_limit_kmh,
                    "overspeed": outside.overspeed_detected,
                    "close_vehicle": outside.close_vehicle,
                    "rapid_approach": outside.rapid_approach,
                    "ttc_seconds": outside.ttc_seconds,
                    "ttc_warning": outside.ttc_warning,
                    "traffic_signal": outside.traffic_signal,
                    "stop_sign": outside.stop_sign_detected,
                    "weather": outside.weather_condition,
                    "weaving": outside.weaving_detected,
                },
                "risk": {
                    "score": fused.score,
                    "level": fused.level.upper(),
                    "category": fused.category,
                    "confidence": fused.confidence,
                    "driver_risk": fused.driver_risk,
                    "road_risk": fused.road_risk,
                    "synergy_risk": fused.synergy_risk,
                    "ttc_headroom_sec": fused.ttc_headroom_sec,
                    "primary_hazard": fused.primary_hazard,
                    "secondary_hazard": fused.secondary_hazard,
                    "reasons": fused.reasons,
                },
                "fps": {
                    "inside": self.state.inside_fps,
                    "outside": self.state.outside_fps,
                },
                "alerts": alerts,
                "meta": {
                    "config_version": self._config_version,
                    "events_version": self._event_store.version,
                },
                "raw_state": raw,
            }

    def storage_status(self) -> dict:
        return self._event_store.status()

    def acknowledge_event(self, event_id: int) -> bool:
        return self._event_store.acknowledge_event(event_id)

    def get_analytics(self) -> dict:
        return self._event_store.get_analytics_summary()

    def get_recent_events(
        self,
        limit: int = 10,
        risk_level: str | None = None,
        category: str | None = None,
        search: str | None = None,
    ) -> list[dict]:
        return self._event_store.fetch_events(limit=limit, risk_level=risk_level, category=category, search=search)

    def export_events_csv(
        self,
        risk_level: str | None = None,
        category: str | None = None,
        search: str | None = None,
    ) -> str:
        return self._event_store.export_csv(risk_level=risk_level, category=category, search=search)

    def get_input_config(self) -> dict:
        with self._lock:
            return {
                "mode": self.state.input.mode,
                "inside_source": self.state.input.inside_source,
                "outside_source": self.state.input.outside_source,
                "enabled": self.state.input.enabled,
                "validation": self._recorded_validation,
            }

    def configure_inputs(
        self,
        mode: str,
        inside_source: str | None = None,
        outside_source: str | None = None,
        *,
        restrict_paths: bool = False,
    ) -> dict:
        normalized_mode = mode.lower().strip()
        if normalized_mode not in {"live", "recorded"}:
            raise ValueError("Mode must be 'live' or 'recorded'.")

        validation_bundle = self._empty_validation_bundle()
        next_inside = ""
        next_outside = ""

        if normalized_mode == "recorded":
            current_config = self.get_input_config()
            next_inside = inside_source.strip() if inside_source is not None else current_config["inside_source"]
            next_outside = outside_source.strip() if outside_source is not None else current_config["outside_source"]
            next_inside, next_outside = self._prepare_recorded_sources(
                next_inside, next_outside, restrict_paths=restrict_paths
            )
            validation_bundle = self._build_recorded_validation_bundle(next_inside, next_outside)

        # Stop concurrent inference while resetting model histories and switching sources.
        with self._inside_infer_lock, self._outside_infer_lock, self._frame_cond:
            if normalized_mode != "recorded":
                next_inside = inside_source.strip() if inside_source is not None else self.state.input.inside_source
                next_outside = outside_source.strip() if outside_source is not None else self.state.input.outside_source
                if restrict_paths and not next_inside.isdigit():
                    raise ValueError("Live inside source must be a local camera index.")
                if restrict_paths and not next_outside.isdigit():
                    raise ValueError("Live outside source must be a local camera index.")

            self.state.input.mode = normalized_mode
            self.state.input.inside_source = next_inside
            self.state.input.outside_source = next_outside
            self._set_playback_info_locked(normalized_mode, next_inside, next_outside)
            self._source_versions["inside"] += 1
            self._source_versions["outside"] += 1
            self._ensure_stream_tracking_locked()
            self._seek_versions["inside"] += 1
            self._seek_versions["outside"] += 1
            self._config_version += 1
            self._ended_streams = {"inside": False, "outside": False}
            self._playback_started_at = time.perf_counter()
            self._playback_offset = 0.0
            self._frame_times = {"inside": 0.0, "outside": 0.0}
            self._media_times = {"inside": None, "outside": None}
            self._recorded_durations = {"inside": None, "outside": None}
            self._feed_health = {name: FeedHealth("unavailable", "Waiting for frame").to_dict() for name in ("inside", "outside")}
            self._degraded_latched = {"inside": False, "outside": False}
            self._replay_buffer.clear()
            self._last_replay_sample = 0.0
            self._last_client_frame_time = {"inside": 0.0, "outside": 0.0}
            self.state.inside = InsideState(available=False, status="Waiting")
            self.state.outside = OutsideState(available=False, traffic_level="Waiting")
            self._inside_monitor.reset()
            self._outside_monitor.reset()
            self._risk_engine.reset()
            self._recorded_validation = (
                validation_bundle if normalized_mode == "recorded" else self._empty_validation_bundle()
            )
            self._push_waiting_placeholders_locked(
                f"Inside {normalized_mode} starting...",
                f"Outside {normalized_mode} starting...",
            )
            self._update_fused_state_locked()
            self._frame_cond.notify_all()

        return self.get_input_config()

    def pause_processing(self) -> dict:
        with self._inside_infer_lock, self._outside_infer_lock, self._lock:
            if self.state.input.enabled and self.state.input.mode == "recorded":
                self._playback_offset = max(0.0, time.perf_counter() - self._playback_started_at) * self._playback_speed
            self.state.input.enabled = False
            self._config_version += 1
            self.state.inside.available = False
            self.state.outside.available = False
            self.state.inside.status = "Stopped"
            self.state.outside.traffic_level = "Stopped"
            self.state.inside.confidence_note = "Processing stopped"
            self.state.outside.confidence_note = "Processing stopped"
            self.state.inside_fps = 0.0
            self.state.outside_fps = 0.0
            self._frame_times = {"inside": 0.0, "outside": 0.0}
            self._media_times = {"inside": None, "outside": None}
            self._update_fused_state_locked()
            self._inside_monitor.reset()
            self._outside_monitor.reset()
            self._risk_engine.reset()
        return self.get_input_config()

    def resume_processing(self) -> dict:
        with self._lock:
            if self.state.input.mode == "recorded" and self._all_recorded_ended_locked():
                self._playback_offset = 0.0
                self._playback_started_at = time.perf_counter()
                self._ensure_stream_tracking_locked()
                self._seek_versions["inside"] += 1
                self._seek_versions["outside"] += 1
                self._inside_monitor.reset()
                self._outside_monitor.reset()
                self._risk_engine.reset()
            elif not self.state.input.enabled and self.state.input.mode == "recorded":
                self._playback_started_at = time.perf_counter() - (self._playback_offset / max(self._playback_speed, 0.25))
            self._ended_streams = {"inside": False, "outside": False}
            self.state.input.enabled = True
            self._config_version += 1
            self._update_fused_state_locked()
            self._frame_cond.notify_all()
        return self.get_input_config()

    async def save_uploaded_recording_stream(
        self,
        stream_name: str,
        filename: str,
        stream,
    ) -> dict:
        if stream_name not in {"inside", "outside"}:
            raise ValueError("Stream must be 'inside' or 'outside'.")

        safe_name = Path(filename or f"{stream_name}.mp4").name
        extension = Path(safe_name).suffix or ".mp4"
        if extension.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise ValueError(f"Unsupported video type '{extension}'. Allowed types: {allowed}.")

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        target = self.settings.upload_dir / f"{stream_name}_{timestamp}_{uuid.uuid4().hex}{extension}"

        total_bytes = 0
        digest = hashlib.sha256()
        try:
            with open(target, "wb") as f:
                async for chunk in stream:
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    if self.settings.upload_max_bytes > 0 and total_bytes > self.settings.upload_max_bytes:
                        max_mb = self.settings.upload_max_bytes / (1024 * 1024)
                        raise ValueError(f"Uploaded file is too large. Limit is {max_mb:.0f} MB.")
                    digest.update(chunk)
                    f.write(chunk)
        except Exception:
            if target.exists():
                target.unlink(missing_ok=True)
            raise

        if total_bytes == 0:
            if target.exists():
                target.unlink(missing_ok=True)
            raise ValueError("Uploaded file is empty.")

        file_hash = digest.hexdigest()
        existing = self._lookup_existing_upload_by_hash(file_hash)
        deduplicated = False
        if existing is not None and existing != target:
            target.unlink(missing_ok=True)
            target = existing
            deduplicated = True
        else:
            if not self._verify_video_file(target):
                target.unlink(missing_ok=True)
                raise ValueError("Uploaded file is not a readable video recording.")
            self._register_upload_hash(file_hash, target)

        target_path = str(target)
        with self._lock:
            self._pending_uploaded_sources[stream_name] = target_path
            pending_inside = self._pending_uploaded_sources["inside"]
            pending_outside = self._pending_uploaded_sources["outside"]
        validation = await run_in_threadpool(self._get_or_build_scene_validation, target_path, stream_name)
        bundle = await run_in_threadpool(
            self._build_recorded_validation_bundle,
            pending_inside,
            pending_outside,
        )
        if not deduplicated:
            await run_in_threadpool(self._prune_upload_dir)
        with self._lock:
            self._recorded_validation = bundle
            self._config_version += 1
        return {
            "path": target_path,
            "deduplicated": deduplicated,
            "validation": validation,
            "bundle": bundle,
        }

    def save_uploaded_recording(self, stream_name: str, filename: str, payload: bytes) -> dict:
        if stream_name not in {"inside", "outside"}:
            raise ValueError("Stream must be 'inside' or 'outside'.")
        if not payload:
            raise ValueError("Uploaded file is empty.")
        if self.settings.upload_max_bytes > 0 and len(payload) > self.settings.upload_max_bytes:
            max_mb = self.settings.upload_max_bytes / (1024 * 1024)
            raise ValueError(f"Uploaded file is too large. Limit is {max_mb:.0f} MB.")

        safe_name = Path(filename or f"{stream_name}.mp4").name
        extension = Path(safe_name).suffix or ".mp4"
        if extension.lower() not in ALLOWED_VIDEO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
            raise ValueError(f"Unsupported video type '{extension}'. Allowed types: {allowed}.")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        target = self.settings.upload_dir / f"{stream_name}_{timestamp}_{uuid.uuid4().hex}{extension}"
        target.write_bytes(payload)
        if not self._verify_video_file(target):
            target.unlink(missing_ok=True)
            raise ValueError("Uploaded file is not a readable video recording.")
        target_path = str(target)
        with self._lock:
            self._pending_uploaded_sources[stream_name] = target_path
            pending_inside = self._pending_uploaded_sources["inside"]
            pending_outside = self._pending_uploaded_sources["outside"]
        validation = self._get_or_build_scene_validation(target_path, stream_name)
        bundle = self._build_recorded_validation_bundle(
            pending_inside,
            pending_outside,
        )
        self._prune_upload_dir()
        with self._lock:
            self._recorded_validation = bundle
            self._config_version += 1
        return {
            "path": target_path,
            "validation": validation,
            "bundle": bundle,
        }

    def frame_stream(self, stream_name: str) -> Generator[bytes, None, None]:
        last_id = -1
        last_sent = 0.0
        self.register_stream_viewer(stream_name, 1)
        try:
            while not self._stop_event.is_set():
                payload, last_id, last_sent = self.wait_next_frame(stream_name, last_id, last_sent, timeout=1.0)
                if payload:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"
        finally:
            self.register_stream_viewer(stream_name, -1)

    def wait_next_frame(self, stream_name: str, last_id: int, last_sent: float, timeout: float = 0.25) -> tuple[bytes, int, float]:
        payload = b""
        with self._frame_cond:
            deadline = time.perf_counter() + timeout
            while not self._stop_event.is_set():
                now = time.perf_counter()
                current_id = self._frame_ids.get(stream_name, 0)
                encoded_id = self._encoded_frame_ids.get(stream_name, -1)
                candidate = self._encoded_jpegs.get(stream_name, b"")
                if encoded_id != current_id or not candidate:
                    raw_frame = self._inside_frame if stream_name == "inside" else self._outside_frame
                    if raw_frame is not None:
                        ok_enc, enc_bytes = self._encode_preview_jpeg(raw_frame)
                        if ok_enc:
                            candidate = enc_bytes
                            self._encoded_jpegs[stream_name] = enc_bytes
                            self._encoded_frame_ids[stream_name] = current_id
                if candidate and (current_id != last_id or (now - last_sent) > 1.0):
                    return candidate, current_id, now
                remaining = deadline - now
                if remaining <= 0:
                    break
                self._frame_cond.wait(timeout=remaining)
        return payload, last_id, last_sent

    def _update_client_fps(self, stream_name: str) -> float:
        state = self._client_fps_state[stream_name]
        state[0] += 1
        fps, count, timer = self._compute_fps(state[0], state[1])
        state[0] = count
        state[1] = timer
        if fps is not None:
            state[2] = fps
        elif state[2] == 0.0:
            elapsed = max(time.perf_counter() - timer, 0.05)
            return round(min(count / elapsed, 30.0), 1)
        return state[2]

    def ingest_client_frame(self, stream_name: str, frame_bytes: bytes) -> dict:
        """Process an incoming client-side frame (e.g. from browser webcam)."""
        nparr = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"success": False, "error": "Failed to decode frame"}

        if not self.state.started:
            self.start()

        now = time.perf_counter()
        with self._lock:
            if not self.state.input.enabled or self.state.input.mode != "live":
                return {"success": False, "error": "Start live mode before sending camera frames"}
            version = self._source_versions[stream_name]
            self._last_client_frame_time[stream_name] = now
            has_viewers = self._stream_viewers.get(stream_name, 0) > 0
            want_draw = has_viewers or self.settings.event_snapshots_enabled

        if stream_name == "inside":
            frame = self._downscale_if_oversized(frame, self.settings.inside_width, self.settings.inside_height)
            with self._inside_infer_lock:
                result, health = self._analyze_quality_checked("inside", frame, now, draw_annotations=want_draw)
            success, enc = self._encode_preview_jpeg(result.frame) if has_viewers else (False, b"")
            client_fps = self._update_client_fps("inside")
            with self._frame_cond:
                if version != self._source_versions[stream_name] or not self.state.input.enabled or self.state.input.mode != "live":
                    return {"success": False, "error": "Input changed while processing frame"}
                self._frame_times[stream_name] = now
                self._media_times[stream_name] = None
                self._feed_health[stream_name] = health.to_dict()
                self._inside_frame = result.frame
                self._frame_ids["inside"] += 1
                if success:
                    self._encoded_jpegs["inside"] = enc
                    self._encoded_frame_ids["inside"] = self._frame_ids["inside"]
                else:
                    self._encoded_frame_ids["inside"] = -1
                self.state.inside = result.state
                self.state.inside_fps = client_fps
                self._update_fused_state_locked()
                self._frame_cond.notify_all()
            return {"success": True, "state": asdict(result.state)}
        else:
            frame = self._downscale_if_oversized(frame, self.settings.outside_width, self.settings.outside_height)
            with self._outside_infer_lock:
                result, health = self._analyze_quality_checked("outside", frame, now, draw_annotations=want_draw)
                self._outside_warmed = True
            success, enc = self._encode_preview_jpeg(result.frame) if has_viewers else (False, b"")
            client_fps = self._update_client_fps("outside")
            with self._frame_cond:
                if version != self._source_versions[stream_name] or not self.state.input.enabled or self.state.input.mode != "live":
                    return {"success": False, "error": "Input changed while processing frame"}
                self._frame_times[stream_name] = now
                self._media_times[stream_name] = None
                self._feed_health[stream_name] = health.to_dict()
                self._outside_frame = result.frame
                self._frame_ids["outside"] += 1
                if success:
                    self._encoded_jpegs["outside"] = enc
                    self._encoded_frame_ids["outside"] = self._frame_ids["outside"]
                else:
                    self._encoded_frame_ids["outside"] = -1
                self.state.outside = result.state
                self.state.outside_fps = client_fps
                self._update_fused_state_locked()
                self._frame_cond.notify_all()
            return {"success": True, "state": asdict(result.state)}

    def _inside_loop(self) -> None:
        self._stream_loop("inside", self.settings.inside_width, self.settings.inside_height, self._inside_monitor.analyze)

    def _outside_loop(self) -> None:
        self._stream_loop("outside", self.settings.outside_width, self.settings.outside_height, self._outside_monitor.analyze)

    def _warm_stream_model_once(self, stream_name: str, width: int, height: int) -> None:
        if stream_name == "inside":
            if self._inside_warmed:
                return
            self._inside_warmed = True
            detector = getattr(self._inside_monitor, "_phone_detector", None)
            if detector is None:
                return
            with self._inside_infer_lock:
                try:
                    crop_sz = min(self.settings.inside_phone_imgsz, 416)
                    dummy = np.zeros((crop_sz, crop_sz, 3), dtype=np.uint8)
                    detector.predict(
                        source=dummy,
                        imgsz=crop_sz,
                        device=self.settings.yolo_device,
                        half=self.settings.yolo_half and self.settings.yolo_device != "cpu",
                        verbose=False,
                    )
                except Exception:
                    pass
            return

        if self._outside_warmed or getattr(self._outside_monitor, "model", None) is None:
            return
        self._outside_warmed = True
        with self._outside_infer_lock:
            try:
                dummy = np.zeros((height, width, 3), dtype=np.uint8)
                self._outside_monitor.model.track(
                    source=dummy,
                    imgsz=self.settings.yolo_imgsz,
                    persist=True,
                    tracker=self.settings.yolo_tracker,
                    device=self.settings.yolo_device,
                    half=self.settings.yolo_half and self.settings.yolo_device != "cpu",
                    verbose=False,
                )
                self._outside_monitor.reset()
            except Exception:
                pass

    def _stream_loop(self, stream_name: str, width: int, height: int, analyzer) -> None:
        cap = None
        frame_count = 0
        timer = time.perf_counter()
        active_version = -1
        active_seek_version = -1
        last_mode = "live"
        last_failed_open_time = 0.0
        source_fps_cached = 0.0
        frame_total_cached = 0
        seq_pos = 0
        warmup_compensated = False
        ema_step_ms = 0.0
        last_ai_res = None
        last_ai_health = None

        while not self._stop_event.is_set():
            loop_started = time.perf_counter()
            if stream_name == "inside" and not self._inside_warmed:
                self._warm_stream_model_once("inside", width, height)

            # 1. If client browser/device is actively streaming frames, pause hardware capture and yield
            if (loop_started - self._last_client_frame_time.get(stream_name, 0.0)) < 3.0:
                if cap is not None:
                    cap = self._reset_capture(cap)
                    source_fps_cached = 0.0
                    frame_total_cached = 0
                    seq_pos = 0
                    warmup_compensated = False
                    last_ai_res = None
                    last_ai_health = None
                    ema_step_ms = 0.0
                time.sleep(0.08)
                continue

            with self._lock:
                self._ensure_stream_tracking_locked()
                source_value = self.state.input.inside_source if stream_name == "inside" else self.state.input.outside_source
                mode = self.state.input.mode
                version = self._source_versions[stream_name]
                seek_version = self._seek_versions.get(stream_name, 0)
                enabled = self.state.input.enabled

            if not enabled:
                cap = self._reset_capture(cap)
                active_version = -1
                active_seek_version = -1
                source_fps_cached = 0.0
                frame_total_cached = 0
                seq_pos = 0
                warmup_compensated = False
                last_ai_res = None
                last_ai_health = None
                ema_step_ms = 0.0
                stopped_frame = self._placeholder_frame(f"{stream_name.title()} stream stopped")
                with self._lock:
                    has_viewers = self._stream_viewers.get(stream_name, 0) > 0
                success, enc = self._encode_preview_jpeg(stopped_frame) if has_viewers else (False, b"")
                with self._frame_cond:
                    if stream_name == "inside":
                        self._inside_frame = stopped_frame
                        self.state.inside.available = False
                        self.state.inside.status = "Stopped"
                        self.state.inside.confidence_note = "Processing stopped"
                    else:
                        self._outside_frame = stopped_frame
                        self.state.outside.available = False
                        self.state.outside.traffic_level = "Stopped"
                        self.state.outside.confidence_note = "Processing stopped"
                    self._frame_ids[stream_name] += 1
                    if success:
                        self._encoded_jpegs[stream_name] = enc
                        self._encoded_frame_ids[stream_name] = self._frame_ids[stream_name]
                    else:
                        self._encoded_frame_ids[stream_name] = -1
                    self.state.inside_fps = 0.0
                    self.state.outside_fps = 0.0
                    self._frame_times[stream_name] = 0.0
                    self._media_times[stream_name] = None
                    self._feed_health[stream_name] = FeedHealth("unavailable", "Processing stopped").to_dict()
                    self._update_fused_state_locked()
                    self._frame_cond.notify_all()
                time.sleep(0.15)
                continue

            if version != active_version or mode != last_mode:
                cap = self._reset_capture(cap)
                active_version = version
                active_seek_version = seek_version
                last_mode = mode
                last_failed_open_time = 0.0
                source_fps_cached = 0.0
                frame_total_cached = 0
                seq_pos = 0
                warmup_compensated = False
                last_ai_res = None
                last_ai_health = None
                ema_step_ms = 0.0

            media_time = None
            explicit_seek = seek_version != active_seek_version
            if explicit_seek:
                active_seek_version = seek_version

            if mode == "recorded" and not source_value.strip():
                cap = self._reset_capture(cap)
                source_fps_cached = 0.0
                frame_total_cached = 0
                seq_pos = 0
                ok, frame = False, None
            else:
                source = self._resolve_source(mode, source_value)
                # Rate-limit hardware camera re-opening attempts to once every 2.5s if not opened
                if cap is None and (loop_started - last_failed_open_time < 2.5):
                    ok, frame = False, None
                else:
                    was_unopened = cap is None or not cap.isOpened()
                    cap = self._ensure_capture(cap, source, width, height, live_grabber=(mode == "live"))
                    if cap is None or not cap.isOpened():
                        last_failed_open_time = loop_started
                        source_fps_cached = 0.0
                        frame_total_cached = 0
                        seq_pos = 0
                        ok, frame = False, None
                    elif mode == "recorded":
                        if was_unopened or source_fps_cached <= 0.0 or frame_total_cached <= 0:
                            source_fps_cached = cap.get(cv2.CAP_PROP_FPS)
                            frame_total_cached = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            seq_pos = 0
                        source_fps = source_fps_cached
                        frame_total = frame_total_cached
                        if not (1.0 < source_fps <= 120.0 and frame_total > 0):
                            ok, frame = False, None
                        else:
                            with self._lock:
                                if version != self._source_versions[stream_name] or mode != self.state.input.mode:
                                    continue
                                speed = self._playback_speed
                                elapsed = max(0.0, loop_started - self._playback_started_at) * speed
                                self._recorded_durations[stream_name] = frame_total / source_fps
                                peer_name = "outside" if stream_name == "inside" else "inside"
                                peer_src = self.state.input.outside_source if stream_name == "inside" else self.state.input.inside_source
                                peer_ended = self._ended_streams.get(peer_name, False)
                                peer_media = self._media_times.get(peer_name)
                            target = int(elapsed * source_fps)
                            if target >= frame_total or (not explicit_seek and seq_pos >= frame_total):
                                with self._lock:
                                    self._ended_streams[stream_name] = True
                                    if self._playback_loop and self._all_recorded_ended_locked():
                                        self._playback_started_at = loop_started
                                        self._playback_offset = 0.0
                                        self._ended_streams = {"inside": False, "outside": False}
                                        self._inside_monitor.reset()
                                        self._outside_monitor.reset()
                                        self._risk_engine.reset()
                                        target = 0
                                        seq_pos = 0
                                        explicit_seek = True
                                    else:
                                        ok, frame = False, None  # Never loop one clip independently.
                            if (target < frame_total and (explicit_seek or seq_pos < frame_total)):
                                # Hold the faster stream softly within 0.28s of an active slower peer so neither trips skew.
                                if (
                                    not explicit_seek
                                    and peer_src.strip()
                                    and not peer_ended
                                    and peer_media is not None
                                    and ((seq_pos / source_fps) - peer_media) > 0.28
                                ):
                                    time.sleep(0.02)
                                    now_after_wait = time.perf_counter()
                                    with self._lock:
                                        if not self.state.input.enabled or version != self._source_versions[stream_name]:
                                            continue
                                        elapsed = max(0.0, now_after_wait - self._playback_started_at) * speed
                                        peer_media = self._media_times.get(peer_name)
                                        peer_ended = self._ended_streams.get(peer_name, False)
                                    target = min(int(elapsed * source_fps), frame_total - 1)

                                with self._lock:
                                    self._ended_streams[stream_name] = False
                                current = seq_pos
                                delta = target - current
                                time_drift = abs(elapsed - (current / source_fps))
                                # Only call cap.set() on explicit seek/loop or external >= 2.5s clock jump.
                                if explicit_seek or time_drift >= 2.5 or delta < -3:
                                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                                    ok, frame = cap.read()
                                    seq_pos = target + 1 if ok else target
                                    last_ai_res = None
                                    last_ai_health = None
                                    media_time = target / source_fps
                                else:
                                    if delta < 0:
                                        wait_sec = min(0.04, max(0.002, (current / source_fps - elapsed) / max(speed, 0.25)))
                                        time.sleep(wait_sec)
                                    elif delta > 0 and speed > 1.5:
                                        # Only grab-skip frames intentionally when user requests 2x/4x speed-up.
                                        skip_steps = min(delta, int(speed))
                                        for _ in range(skip_steps):
                                            if current >= frame_total - 1 or not cap.grab():
                                                break
                                            current += 1
                                    current_idx = min(current, frame_total - 1)
                                    ok, frame = cap.read()
                                    seq_pos = current_idx + 1 if ok else current_idx
                                    media_time = current_idx / source_fps
                                    if ok and delta >= 1:
                                        with self._lock:
                                            peer_is_slower = (
                                                peer_src.strip()
                                                and not peer_ended
                                                and peer_media is not None
                                                and media_time > (peer_media + 0.05)
                                            )
                                            if not peer_is_slower:
                                                speed_now = max(self._playback_speed, 0.25)
                                                anchor = time.perf_counter() - (media_time / speed_now)
                                                if anchor > self._playback_started_at:
                                                    self._playback_started_at = anchor
                    else:
                        ok, frame = cap.read()

            if not ok or frame is None:
                infer_lock = self._inside_infer_lock if stream_name == "inside" else self._outside_infer_lock
                with infer_lock, self._lock:
                    if version != self._source_versions[stream_name] or not self.state.input.enabled:
                        continue
                    if not self._degraded_latched[stream_name]:
                        monitor = self._inside_monitor if stream_name == "inside" else self._outside_monitor
                        monitor.reset()
                        self._degraded_latched[stream_name] = True
                    if mode == "recorded" and frame_total_cached > 0 and seq_pos >= max(frame_total_cached - 1, 1):
                        self._ended_streams[stream_name] = True
                    ended_clip = mode == "recorded" and self._ended_streams.get(stream_name, False)
                    has_viewers = self._stream_viewers.get(stream_name, 0) > 0
                fallback = self._build_unavailable_message(stream_name, mode, source_value, ended=ended_clip)
                placeholder = self._placeholder_frame(fallback)
                success, enc = self._encode_preview_jpeg(placeholder) if has_viewers else (False, b"")
                if stream_name == "inside":
                    result_frame = placeholder
                    result_state = InsideState(
                        available=False,
                        face_detected=False,
                        status="Unavailable",
                        ear=0.0,
                        drowsy_frames=0,
                        confidence_note=fallback,
                    )
                else:
                    result_frame = placeholder
                    result_state = OutsideState(
                        available=False,
                        vehicle_count=0,
                        tracked_count=0,
                        close_vehicle=False,
                        traffic_level="Unavailable",
                        confidence_note=fallback,
                    )
                time.sleep(0.2)
                fps = 0.0
                progress = 100.0 if ended_clip else 0.0
                with self._frame_cond:
                    if version != self._source_versions[stream_name] or not self.state.input.enabled:
                        continue
                    self._frame_times[stream_name] = 0.0
                    self._media_times[stream_name] = None
                    self._feed_health[stream_name] = FeedHealth("unavailable", fallback).to_dict()
                    if stream_name == "inside":
                        self._inside_frame = result_frame
                        self.state.inside = result_state
                        self.state.playback.inside_progress = progress
                        self.state.inside_fps = fps
                    else:
                        self._outside_frame = result_frame
                        self.state.outside = result_state
                        self.state.playback.outside_progress = progress
                        self.state.outside_fps = fps
                    self._frame_ids[stream_name] += 1
                    if success:
                        self._encoded_jpegs[stream_name] = enc
                        self._encoded_frame_ids[stream_name] = self._frame_ids[stream_name]
                    else:
                        self._encoded_frame_ids[stream_name] = -1
                    self._update_fused_state_locked()
                    self._frame_cond.notify_all()
                # Perform one-time idle YOLO warmup while offline so switching to Recorded or Browser Camera is instant
                if stream_name == "outside" and not self._outside_warmed:
                    self._warm_stream_model_once("outside", width, height)
                continue

            frame = self._downscale_if_oversized(frame, width, height)
            with self._lock:
                has_viewers = self._stream_viewers.get(stream_name, 0) > 0
                want_draw = has_viewers or self.settings.event_snapshots_enabled

            monitor = self._inside_monitor if stream_name == "inside" else self._outside_monitor
            ran_full_ai = True
            if (
                mode == "recorded"
                and seq_pos > 2
                and last_ai_res is not None
                and last_ai_health is not None
                and last_ai_health.status == "ok"
                and hasattr(monitor, "annotate_cached")
                and ema_step_ms > 0.0
                and source_fps_cached > 1.0
            ):
                frame_budget_ms = 1000.0 / (source_fps_cached * max(self._playback_speed, 0.25))
                infer_every = 1 if ema_step_ms <= frame_budget_ms * 1.1 else min(6, max(2, int(math.ceil(ema_step_ms / max(frame_budget_ms, 8.0)))))
                if infer_every > 1 and (seq_pos % infer_every != 0):
                    quick_health, _, _, _ = assess_frame_with_features(frame)
                    if quick_health.status == "ok":
                        shown = monitor.annotate_cached(frame) if want_draw else frame
                        result = SimpleNamespace(state=last_ai_res.state, frame=shown)
                        health = quick_health
                        ran_full_ai = False

            if ran_full_ai:
                infer_started = time.perf_counter()
                infer_lock = self._inside_infer_lock if stream_name == "inside" else self._outside_infer_lock
                with infer_lock:
                    result, health = self._analyze_quality_checked(
                        stream_name,
                        frame,
                        media_time if media_time is not None else loop_started,
                        draw_annotations=want_draw,
                    )
                    if stream_name == "outside":
                        self._outside_warmed = True
                step_ms = (time.perf_counter() - infer_started) * 1000.0
                ema_step_ms = step_ms if ema_step_ms <= 0.0 else (0.35 * step_ms + 0.65 * ema_step_ms)
                last_ai_res = result
                last_ai_health = health
                if mode == "recorded" and not warmup_compensated and seq_pos <= 2:
                    warmup_compensated = True
                    warmup_cost = time.perf_counter() - loop_started
                    if warmup_cost > 0.12:
                        with self._lock:
                            speed_now = max(self._playback_speed, 0.25)
                            cur_elapsed = max(0.0, time.perf_counter() - self._playback_started_at) * speed_now
                            if cur_elapsed < 25.0 and media_time is not None:
                                anchor = time.perf_counter() - (media_time / speed_now)
                                if anchor > self._playback_started_at:
                                    self._playback_started_at = anchor

            success, enc = self._encode_preview_jpeg(result.frame) if has_viewers else (False, b"")
            frame_count += 1
            fps, frame_count, timer = self._compute_fps(frame_count, timer)
            progress = (
                round(min(max((seq_pos / frame_total_cached) * 100.0, 0.0), 100.0), 1)
                if mode == "recorded" and frame_total_cached > 0
                else (self._capture_progress(cap, frame_total=frame_total_cached) if mode == "recorded" and cap is not None else 0.0)
            )
            with self._frame_cond:
                if version != self._source_versions[stream_name] or not self.state.input.enabled or mode != self.state.input.mode:
                    continue
                self._frame_times[stream_name] = loop_started
                self._media_times[stream_name] = media_time
                self._feed_health[stream_name] = health.to_dict()
                if stream_name == "inside":
                    self._inside_frame = result.frame
                    self.state.inside = result.state
                    self.state.playback.inside_progress = progress
                    if fps is not None:
                        self.state.inside_fps = fps
                else:
                    self._outside_frame = result.frame
                    self.state.outside = result.state
                    self.state.playback.outside_progress = progress
                    if fps is not None:
                        self.state.outside_fps = fps
                self._frame_ids[stream_name] += 1
                if success:
                    self._encoded_jpegs[stream_name] = enc
                    self._encoded_frame_ids[stream_name] = self._frame_ids[stream_name]
                else:
                    self._encoded_frame_ids[stream_name] = -1
                self._update_fused_state_locked()
                self._frame_cond.notify_all()

            if mode == "recorded" and cap is not None:
                self._pace_recorded_playback(cap, loop_started, self._playback_speed, source_fps=source_fps_cached)

        self._reset_capture(cap)

    def _all_recorded_ended_locked(self) -> bool:
        for name, src in (("inside", self.state.input.inside_source), ("outside", self.state.input.outside_source)):
            if src.strip() and not self._ended_streams.get(name, False):
                return False
        return True

    def _update_fused_state_locked(self) -> None:
        inside, outside = self._effective_states_locked()
        self._last_availability = (inside.available, outside.available)
        self.state.playback.inside_timestamp_sec = self._media_times["inside"]
        self.state.playback.outside_timestamp_sec = self._media_times["outside"]
        self.state.playback.speed = getattr(self, "_playback_speed", 1.0)
        self.state.playback.loop = getattr(self, "_playback_loop", False)
        self.state.playback.ended = bool(
            self.state.input.mode == "recorded"
            and not self.state.playback.loop
            and (self.state.input.inside_source.strip() or self.state.input.outside_source.strip())
            and self._all_recorded_ended_locked()
        )
        durations = [d for d in self._recorded_durations.values() if d is not None and d > 0]
        dur_sec = round(max(durations), 2) if durations else 0.0
        self.state.playback.duration_sec = dur_sec
        if self.state.input.mode == "recorded":
            if self.state.input.enabled:
                pos = (time.perf_counter() - self._playback_started_at) * self.state.playback.speed
            else:
                pos = self._playback_offset
            self.state.playback.position_sec = round(max(0.0, min(pos, dur_sec)) if dur_sec > 0 else max(0.0, pos), 2)
        else:
            self.state.playback.position_sec = 0.0
        self.state.playback.sync_status = (
            "aligned" if self.state.input.mode == "recorded" and inside.available and outside.available
            else "incomplete" if self.state.input.mode == "recorded" else "not_recorded"
        )
        fused = self._risk_engine.evaluate(inside, outside)
        self.state.fused = fused
        now = time.perf_counter()
        sample = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "inside_media_sec": self._media_times["inside"],
            "outside_media_sec": self._media_times["outside"],
            "inside_status": inside.status,
            "outside_traffic": outside.traffic_level,
            "feed_health": self._health_for_states_locked(inside, outside),
            "level": fused.level,
            "score": fused.score,
            "category": fused.category,
            "reasons": list(fused.reasons),
        }
        if now - self._last_replay_sample >= 1.0:
            self._replay_buffer.append(sample)
            self._last_replay_sample = now
        if fused.level in {"High", "Critical"} and not self._stop_event.is_set():
            history = list(self._replay_buffer)
            if not history or history[-1] is not sample:
                history.append(sample)
            self._event_store.enqueue_event(
                fused=fused,
                inside_state=inside,
                outside_state=outside,
                inside_frame=self._inside_frame,
                outside_frame=self._outside_frame,
                replay=history,
            )

    @staticmethod
    def _compute_fps(frame_count: int, timer: float) -> tuple[float | None, int, float]:
        now = time.perf_counter()
        elapsed = now - timer
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            return round(fps, 1), 0, now
        return None, frame_count, timer

    @classmethod
    def _ensure_capture(
        cls,
        cap: cv2.VideoCapture | _LatestCapture | None,
        source: int | str,
        width: int,
        height: int,
        live_grabber: bool = False,
    ) -> cv2.VideoCapture | _LatestCapture | None:
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            cap.release()
            cap = None

        raw_cap = None
        try:
            if isinstance(source, int) and sys.platform == "win32":
                try:
                    candidate = cv2.VideoCapture(source, cv2.CAP_DSHOW)
                    if candidate.isOpened():
                        raw_cap = candidate
                    else:
                        candidate.release()
                except Exception:
                    raw_cap = None
            if raw_cap is None:
                raw_cap = cv2.VideoCapture(source)
        except Exception:
            return None

        if not raw_cap.isOpened():
            raw_cap.release()
            return None

        raw_cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        raw_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        raw_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return _LatestCapture(raw_cap) if live_grabber else raw_cap

    @staticmethod
    def _reset_capture(cap: cv2.VideoCapture | _LatestCapture | None) -> None:
        if cap is not None:
            cap.release()
        return None

    @staticmethod
    def _resolve_source(mode: str, source_value: str) -> int | str:
        if mode == "live" and source_value.strip().isdigit():
            return int(source_value.strip())
        return source_value

    def _set_playback_info_locked(self, mode: str, inside_source: str, outside_source: str) -> None:
        if mode == "recorded":
            self.state.playback.inside_name = Path(inside_source).name
            self.state.playback.outside_name = Path(outside_source).name
        else:
            self.state.playback.inside_name = ""
            self.state.playback.outside_name = ""
        self.state.playback.inside_progress = 0.0
        self.state.playback.outside_progress = 0.0

    @staticmethod
    def _capture_progress(cap: cv2.VideoCapture | _LatestCapture, frame_total: int | None = None) -> float:
        total_frames = float(frame_total) if (frame_total is not None and frame_total > 0) else cap.get(cv2.CAP_PROP_FRAME_COUNT)
        current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
        if total_frames <= 0:
            return 0.0
        progress = max(0.0, min((current_frame / total_frames) * 100.0, 100.0))
        return round(progress, 1)

    @staticmethod
    def _pace_recorded_playback(
        cap: cv2.VideoCapture | _LatestCapture,
        loop_started: float,
        speed: float = 1.0,
        source_fps: float | None = None,
    ) -> None:
        fps = float(source_fps) if (source_fps is not None and 1.0 < source_fps <= 60.0) else cap.get(cv2.CAP_PROP_FPS)
        if fps <= 1 or fps > 60:
            fps = 25.0
        target_delay = 1.0 / (fps * max(speed, 0.25))
        elapsed = time.perf_counter() - loop_started
        if elapsed < target_delay:
            time.sleep(target_delay - elapsed)

    # ------------------------------------------------------------------
    # Upload Deduplication, Media Library, Playback, Tuning & Fast Scan
    # ------------------------------------------------------------------

    def _hash_index_path(self) -> Path:
        return self.settings.upload_dir / ".upload_hashes.json"

    def _load_upload_hash_index(self) -> None:
        idx_path = self._hash_index_path()
        if idx_path.is_file():
            try:
                data = json.loads(idx_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._upload_hash_index = {str(k): str(v) for k, v in data.items()}
            except Exception:
                self._upload_hash_index = {}

    def _save_upload_hash_index(self) -> None:
        try:
            self._hash_index_path().write_text(json.dumps(self._upload_hash_index), encoding="utf-8")
        except OSError:
            pass

    def _lookup_existing_upload_by_hash(self, file_hash: str) -> Path | None:
        norm = file_hash.strip().lower()
        if not norm:
            return None
        with self._lock:
            fname = self._upload_hash_index.get(norm)
        if fname:
            candidate = self.settings.upload_dir / fname
            if candidate.is_file():
                return candidate
        for p in self.settings.upload_dir.iterdir():
            if not p.is_file() or p.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS:
                continue
            digest = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            h = digest.hexdigest()
            self._register_upload_hash(h, p)
            if h == norm:
                return p
        return None

    def _register_upload_hash(self, file_hash: str, path: Path) -> None:
        with self._lock:
            self._upload_hash_index[file_hash.lower()] = path.name
            self._save_upload_hash_index()

    def preflight_upload_hash(self, stream_name: str, file_hash: str) -> dict | None:
        if stream_name not in {"inside", "outside"}:
            raise ValueError("Stream must be 'inside' or 'outside'.")
        existing = self._lookup_existing_upload_by_hash(file_hash)
        if existing is None:
            return None
        target_path = str(existing)
        with self._lock:
            self._pending_uploaded_sources[stream_name] = target_path
            pending_inside = self._pending_uploaded_sources["inside"]
            pending_outside = self._pending_uploaded_sources["outside"]
        validation = self._get_or_build_scene_validation(target_path, stream_name)
        bundle = self._build_recorded_validation_bundle(pending_inside, pending_outside)
        with self._lock:
            self._recorded_validation = bundle
            self._config_version += 1
        return {
            "found": True,
            "path": target_path,
            "validation": validation,
            "bundle": bundle,
        }

    def _inspect_video_meta(self, path: Path) -> dict:
        key = f"{path.resolve()}:{path.stat().st_mtime_ns}:{path.stat().st_size}"
        with self._lock:
            cached = self._media_meta_cache.get(key)
        if cached is not None:
            return cached
        info = {
            "name": path.name,
            "path": path.as_posix(),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            "duration_sec": 0.0,
            "resolution": "",
            "hint": "inside" if "inside" in path.name.lower() else ("outside" if "outside" in path.name.lower() else "video"),
        }
        cap = cv2.VideoCapture(str(path))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if w > 0 and h > 0:
                info["resolution"] = f"{w}x{h}"
            if 1.0 < fps <= 120.0 and frames > 0:
                info["duration_sec"] = round(frames / fps, 1)
        with self._lock:
            self._media_meta_cache[key] = info
        return info

    def list_media_library(self) -> dict:
        samples = []
        assets_dir = _PROJECT_ROOT / "data" / "test_assets"
        if assets_dir.is_dir():
            for p in sorted(assets_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS:
                    item = self._inspect_video_meta(p)
                    item["path"] = f"data/test_assets/{p.name}"
                    samples.append(item)

        uploads = []
        if self.settings.upload_dir.is_dir():
            files = [p for p in self.settings.upload_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS]
            files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            for p in files[:30]:
                item = self._inspect_video_meta(p)
                try:
                    item["path"] = p.resolve().relative_to(_PROJECT_ROOT).as_posix()
                except ValueError:
                    item["path"] = str(p)
                uploads.append(item)
        return {"samples": samples, "uploads": uploads}

    def list_cameras(self) -> list[dict]:
        with self._lock:
            in_use_active = set()
            if self.state.input.enabled and self.state.input.mode == "live":
                for val, st_avail in (
                    (self.state.input.inside_source, self.state.inside.available),
                    (self.state.input.outside_source, self.state.outside.available),
                ):
                    if val.strip().isdigit() and st_avail:
                        in_use_active.add(int(val.strip()))
        cameras = []
        for idx in range(4):
            if idx in in_use_active:
                cameras.append({"index": idx, "label": f"Camera {idx} (Active)", "available": True})
                continue
            if sys.platform == "win32":
                try:
                    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                except Exception:
                    cap = cv2.VideoCapture(idx)
            else:
                cap = cv2.VideoCapture(idx)
            try:
                ok = cap.isOpened()
                if ok:
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    cameras.append({"index": idx, "label": f"Camera {idx} ({w}x{h})", "available": True})
            finally:
                cap.release()
        return cameras

    def set_playback_controls(
        self,
        *,
        speed: float | None = None,
        seek_sec: float | None = None,
        loop: bool | None = None,
        replay: bool = False,
    ) -> dict:
        with self._inside_infer_lock, self._outside_infer_lock, self._frame_cond:
            now = time.perf_counter()
            if speed is not None:
                if speed not in {0.5, 1.0, 2.0, 4.0}:
                    raise ValueError("Playback speed must be 0.5, 1.0, 2.0, or 4.0.")
                cur_media = max(0.0, (now - self._playback_started_at) * self._playback_speed) if self.state.input.enabled else self._playback_offset
                self._playback_speed = float(speed)
                self._playback_started_at = now - (cur_media / self._playback_speed)
                self._playback_offset = cur_media
            if loop is not None:
                self._playback_loop = bool(loop)
            if replay:
                seek_sec = 0.0
                self.state.input.enabled = True
            if seek_sec is not None:
                if seek_sec < 0:
                    raise ValueError("Seek position cannot be negative.")
                durations = [d for d in self._recorded_durations.values() if d is not None and d > 0]
                max_dur = max(durations) if durations else None
                target_sec = min(float(seek_sec), max_dur) if max_dur else float(seek_sec)
                self._playback_started_at = now - (target_sec / max(self._playback_speed, 0.25))
                self._playback_offset = target_sec
                self._ended_streams = {"inside": False, "outside": False}
                self._ensure_stream_tracking_locked()
                self._seek_versions["inside"] += 1
                self._seek_versions["outside"] += 1
                self._inside_monitor.reset()
                self._outside_monitor.reset()
                self._risk_engine.reset()
            self._config_version += 1
            self._update_fused_state_locked()
            self._frame_cond.notify_all()
        return asdict(self.state.playback)

    def run_fast_recorded_scan(
        self,
        inside_source: str,
        outside_source: str,
        sample_hz: float = 2.0,
        restrict_paths: bool = True,
    ) -> dict:
        if not 0.5 <= sample_hz <= 8.0:
            raise ValueError("sample_hz must be between 0.5 and 8.0.")
        next_in, next_out = self._prepare_recorded_sources(inside_source, outside_source, restrict_paths=restrict_paths)
        started = time.perf_counter()
        cap_in = cv2.VideoCapture(next_in) if next_in else None
        cap_out = cv2.VideoCapture(next_out) if next_out else None
        try:
            in_fps = cap_in.get(cv2.CAP_PROP_FPS) if (cap_in and cap_in.isOpened()) else 0.0
            in_cnt = int(cap_in.get(cv2.CAP_PROP_FRAME_COUNT)) if (cap_in and cap_in.isOpened()) else 0
            out_fps = cap_out.get(cv2.CAP_PROP_FPS) if (cap_out and cap_out.isOpened()) else 0.0
            out_cnt = int(cap_out.get(cv2.CAP_PROP_FRAME_COUNT)) if (cap_out and cap_out.isOpened()) else 0
            durs = []
            if 1.0 < in_fps <= 120.0 and in_cnt > 0:
                durs.append(in_cnt / in_fps)
            if 1.0 < out_fps <= 120.0 and out_cnt > 0:
                durs.append(out_cnt / out_fps)
            if not durs:
                raise ValueError("Could not read valid video duration for fast scan.")
            total_dur = max(durs)
            steps = min(int(total_dur * sample_hz) + 1, 240)
            step_sec = total_dur / max(steps, 1)
            engine = RiskEngine(self.settings)
            highlights = []
            peak_score = 0
            peak_level = "Low"
            samples_run = 0

            with self._inside_infer_lock, self._outside_infer_lock:
                self._inside_monitor.reset()
                self._outside_monitor.reset()
                pos_in = 0
                pos_out = 0

                def _read_target(cap: cv2.VideoCapture, cur_pos: int, target_idx: int) -> tuple[bool, np.ndarray | None, int]:
                    delta = target_idx - cur_pos
                    if 0 < delta <= 90:
                        for _ in range(delta):
                            if not cap.grab():
                                return False, None, cur_pos
                            cur_pos += 1
                        ok_r, frm = cap.read()
                        return ok_r, frm, (cur_pos + 1 if ok_r else cur_pos)
                    if delta == 0:
                        ok_r, frm = cap.read()
                        return ok_r, frm, (cur_pos + 1 if ok_r else cur_pos)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                    ok_r, frm = cap.read()
                    return ok_r, frm, (target_idx + 1 if ok_r else cur_pos)

                for idx in range(steps):
                    t = round(idx * step_sec, 2)
                    in_state = InsideState(available=False, status="Unavailable", confidence_note="No inside clip")
                    out_state = OutsideState(available=False, traffic_level="Unavailable", confidence_note="No outside clip")
                    if cap_in and cap_in.isOpened() and in_fps > 1.0:
                        target_in = int(t * in_fps)
                        if target_in < in_cnt:
                            ok, frame, pos_in = _read_target(cap_in, pos_in, target_in)
                            if ok and frame is not None:
                                frame = self._downscale_if_oversized(frame, self.settings.inside_width, self.settings.inside_height)
                                res_in, _ = self._analyze_quality_checked("inside", frame, t, draw_annotations=False)
                                in_state = res_in.state
                    if cap_out and cap_out.isOpened() and out_fps > 1.0:
                        target_out = int(t * out_fps)
                        if target_out < out_cnt:
                            ok, frame, pos_out = _read_target(cap_out, pos_out, target_out)
                            if ok and frame is not None:
                                frame = self._downscale_if_oversized(frame, self.settings.outside_width, self.settings.outside_height)
                                res_out, _ = self._analyze_quality_checked("outside", frame, t, draw_annotations=False)
                                out_state = res_out.state
                    fused = engine.evaluate(in_state, out_state)
                    samples_run += 1
                    if fused.score >= peak_score:
                        peak_score = fused.score
                        peak_level = fused.level
                    if fused.level in {"Medium", "High", "Critical"}:
                        highlights.append({
                            "sec": t,
                            "level": fused.level,
                            "score": fused.score,
                            "category": fused.category,
                            "reason": fused.reasons[0] if fused.reasons else "",
                        })
                self._inside_monitor.reset()
                self._outside_monitor.reset()

            compact = []
            for h in highlights:
                if compact and h["sec"] - compact[-1]["sec"] <= 2.5 and h["category"] == compact[-1]["category"]:
                    if h["score"] > compact[-1]["score"]:
                        compact[-1] = h
                else:
                    compact.append(h)

            return {
                "duration_sec": round(total_dur, 2),
                "samples_analyzed": samples_run,
                "wall_time_ms": round((time.perf_counter() - started) * 1000.0, 1),
                "peak_score": peak_score,
                "peak_level": peak_level,
                "highlights": compact[:30],
            }
        finally:
            if cap_in is not None:
                cap_in.release()
            if cap_out is not None:
                cap_out.release()

    def get_runtime_settings(self) -> dict:
        with self._lock:
            return {
                "outside_profile": self.settings.outside_profile,
                "yolo_model": self.settings.yolo_model,
                "yolo_confidence": self.settings.yolo_confidence,
                "yolo_imgsz": self.settings.yolo_imgsz,
                "ear_threshold": self.settings.ear_threshold,
                "event_snapshots_enabled": self.settings.event_snapshots_enabled,
                "device": self.settings.yolo_device,
            }

    def update_runtime_settings(
        self,
        *,
        outside_profile: str | None = None,
        yolo_confidence: float | None = None,
        ear_threshold: float | None = None,
        event_snapshots_enabled: bool | None = None,
    ) -> dict:
        need_model_reload = None
        with self._lock:
            if outside_profile is not None:
                prof = outside_profile.strip().lower()
                if prof not in {"speed", "balanced", "accuracy"}:
                    raise ValueError("Profile must be speed, balanced, or accuracy.")
                defaults = _profile_defaults(prof)
                new_model = _resolve_model_path(defaults["YOLO_MODEL"])
                if new_model != self.settings.yolo_model:
                    need_model_reload = new_model
                self.settings.outside_profile = prof
                self.settings.yolo_model = new_model
                self.settings.yolo_confidence = float(defaults["YOLO_CONFIDENCE"])
                self.settings.yolo_iou = float(defaults["YOLO_IOU"])
                self.settings.yolo_imgsz = int(defaults["YOLO_IMGSZ"])
                self.settings.min_vehicle_box_area = int(defaults["MIN_VEHICLE_BOX_AREA"])
            if yolo_confidence is not None:
                if not 0.1 <= yolo_confidence <= 0.8:
                    raise ValueError("YOLO confidence must be between 0.1 and 0.8.")
                self.settings.yolo_confidence = round(float(yolo_confidence), 2)
            if ear_threshold is not None:
                if not 0.14 <= ear_threshold <= 0.34:
                    raise ValueError("EAR threshold must be between 0.14 and 0.34.")
                self.settings.ear_threshold = round(float(ear_threshold), 2)
            if event_snapshots_enabled is not None:
                self.settings.event_snapshots_enabled = bool(event_snapshots_enabled)
            self._config_version += 1

        if need_model_reload is not None:
            from ultralytics import YOLO
            with self._outside_infer_lock:
                self._outside_monitor.model = YOLO(need_model_reload)
                self._outside_monitor.reset()
                self._outside_warmed = False
        return self.get_runtime_settings()

    def start_inside_calibration(self, frames: int = 20) -> dict:
        with self._inside_infer_lock:
            self._inside_monitor.start_calibration(frames=frames)
        return {"message": f"Hold neutral forward gaze for ~{frames} frames to calibrate."}

    def export_session_bundle_bytes(self) -> bytes:
        buf = io.BytesIO()
        events = self._event_store.fetch_events(limit=500)
        summary = self._event_store.get_analytics_summary()
        csv_text = self._event_store.export_csv()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("incidents.csv", csv_text)
            zf.writestr("analytics_summary.json", json.dumps(summary, indent=2))
            zf.writestr("events_timeline.json", json.dumps(events, indent=2))
            snap_count = 0
            for ev in events:
                for key in ("inside_snapshot_url", "outside_snapshot_url"):
                    url = ev.get(key, "")
                    if url.startswith("/events-media/") and snap_count < 60:
                        fname = Path(url).name
                        snap_path = self.settings.snapshot_dir / fname
                        if snap_path.is_file():
                            zf.write(snap_path, f"snapshots/{fname}")
                            snap_count += 1
        return buf.getvalue()

    @staticmethod
    def _build_unavailable_message(stream_name: str, mode: str, source_value: str, ended: bool = False) -> str:
        stream_label = "Inside" if stream_name == "inside" else "Outside"
        if mode == "recorded" and not source_value.strip():
            return f"No {stream_label.lower()} recorded video selected"
        if mode == "recorded" and ended:
            return f"{stream_label} recording finished: {Path(source_value).name}"
        label = "camera" if mode == "live" else "video"
        return f"{stream_label} {label} unavailable: {source_value}"

    @staticmethod
    def _verify_video_file(path: Path) -> bool:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return False
        try:
            ok, frame = cap.read()
            return bool(ok and frame is not None)
        finally:
            cap.release()

    def _prune_upload_dir(self) -> None:
        if not self.settings.upload_dir.exists():
            return
        with self._lock:
            protected = {
                Path(p).name
                for p in (
                    self.state.input.inside_source,
                    self.state.input.outside_source,
                    self._pending_uploaded_sources.get("inside", ""),
                    self._pending_uploaded_sources.get("outside", ""),
                )
                if p
            }
        files = [
            p for p in self.settings.upload_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTENSIONS
        ]
        files.sort(key=lambda p: (p.stat().st_mtime, p.name))
        total_bytes = sum(p.stat().st_size for p in files)
        remaining_count = len(files)
        for p in files:
            if (
                remaining_count <= self.settings.upload_retention_max_files
                and total_bytes <= self.settings.upload_retention_max_bytes
            ):
                break
            if p.name in protected:
                continue
            try:
                sz = p.stat().st_size
                p.unlink(missing_ok=True)
                total_bytes -= sz
                remaining_count -= 1
            except OSError:
                logger.warning("Could not prune old upload %s", p.name)

    @staticmethod
    def _allowed_recorded_roots(upload_dir: Path) -> tuple[Path, ...]:
        return (
            upload_dir.resolve(),
            (_PROJECT_ROOT / "data" / "test_assets").resolve(),
        )

    @classmethod
    def _validate_recorded_source(cls, source_value: str, stream_name: str, upload_dir: Path | None = None, restrict_paths: bool = False) -> None:
        candidate = Path(source_value)
        if restrict_paths:
            resolved = candidate.resolve()
            allowed_roots = cls._allowed_recorded_roots(upload_dir or Path("data/uploads"))
            if not any(resolved.is_relative_to(root) for root in allowed_roots):
                raise ValueError(f"{stream_name.title()} video path must stay inside uploaded files or sample test assets.")
            if resolved.suffix.lower() not in ALLOWED_VIDEO_EXTENSIONS or not resolved.is_file():
                raise ValueError(f"{stream_name.title()} video file was not found or has an unsupported format.")
            return
        if not candidate.exists():
            raise ValueError(f"{stream_name.title()} video not found: {source_value}")

    def _prepare_recorded_sources(self, inside_source: str, outside_source: str, restrict_paths: bool = False) -> tuple[str, str]:
        inside_candidate = self._normalize_optional_recorded_source(inside_source)
        outside_candidate = self._normalize_optional_recorded_source(outside_source)

        with self._lock:
            pending_in = self._pending_uploaded_sources.get("inside", "")
            pending_out = self._pending_uploaded_sources.get("outside", "")

        if not inside_candidate and pending_in:
            if Path(pending_in).exists():
                inside_candidate = pending_in

        if not outside_candidate and pending_out:
            if Path(pending_out).exists():
                outside_candidate = pending_out

        if not inside_candidate and not outside_candidate:
            raise ValueError("Upload or enter at least one inside or outside video for recorded mode.")

        if inside_candidate:
            self._validate_recorded_source(inside_candidate, "inside", self.settings.upload_dir, restrict_paths=restrict_paths)
        if outside_candidate:
            self._validate_recorded_source(outside_candidate, "outside", self.settings.upload_dir, restrict_paths=restrict_paths)

        return inside_candidate, outside_candidate

    @staticmethod
    def _normalize_optional_recorded_source(source_value: str) -> str:
        stripped = source_value.strip()
        if stripped.isdigit():
            return ""
        return stripped

    @staticmethod
    def _empty_scene_validation(stream_name: str) -> dict:
        return {
            "stream": stream_name,
            "scene": "unknown",
            "confidence": 0.0,
            "face_ratio": 0.0,
            "vehicle_ratio": 0.0,
            "sampled_frames": 0,
            "warning": "",
            "summary": "No validation yet",
            "source": "",
        }

    def _empty_validation_bundle(self) -> dict:
        return {
            "inside": self._empty_scene_validation("inside"),
            "outside": self._empty_scene_validation("outside"),
            "warnings": [],
        }

    def _build_recorded_validation_bundle(self, inside_source: str, outside_source: str) -> dict:
        inside_validation = (
            self._get_or_build_scene_validation(inside_source, "inside")
            if inside_source
            else self._empty_scene_validation("inside")
        )
        outside_validation = (
            self._get_or_build_scene_validation(outside_source, "outside")
            if outside_source
            else self._empty_scene_validation("outside")
        )
        warnings = self._combine_validation_warnings(inside_validation, outside_validation)
        return {
            "inside": inside_validation,
            "outside": outside_validation,
            "warnings": warnings,
        }

    @staticmethod
    def _placeholder_frame(message: str) -> np.ndarray:
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        frame[:] = (18, 25, 38)
        cv2.putText(frame, message, (40, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (236, 240, 241), 2)
        return frame

    def _get_or_build_scene_validation(self, source_value: str, expected_stream: str) -> dict:
        if not source_value:
            return self._empty_scene_validation(expected_stream)
        cache_key = f"{expected_stream}:{source_value}"
        with self._lock:
            cached = self._validation_cache.get(cache_key)
        if cached is not None:
            return cached
        validation = self._inspect_recorded_scene(source_value, expected_stream)
        with self._lock:
            if len(self._validation_cache) >= _MAX_VALIDATION_CACHE:
                oldest = next(iter(self._validation_cache))
                del self._validation_cache[oldest]
            self._validation_cache[cache_key] = validation
        return validation

    def _combine_validation_warnings(self, inside_validation: dict, outside_validation: dict) -> list[str]:
        warnings: list[str] = []
        for validation in (inside_validation, outside_validation):
            if validation["warning"]:
                warnings.append(validation["warning"])

        inside_scene = inside_validation["scene"]
        outside_scene = outside_validation["scene"]
        if inside_scene == "road" and outside_scene == "cabin":
            warnings.insert(
                0,
                "Uploads look swapped: the inside stream appears road-facing and the outside stream appears cabin-facing.",
            )
        return list(dict.fromkeys(warnings))

    def _inspect_recorded_scene(self, source_value: str, expected_stream: str) -> dict:
        validation = self._empty_scene_validation(expected_stream)
        validation["source"] = source_value

        path = Path(source_value)
        if not path.exists():
            validation["warning"] = f"{expected_stream.title()} source does not exist for validation."
            validation["summary"] = validation["warning"]
            return validation

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            validation["warning"] = f"{expected_stream.title()} source could not be opened for validation."
            validation["summary"] = validation["warning"]
            return validation

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_val = cap.get(cv2.CAP_PROP_FPS)
            max_samples = max(self.settings.upload_validation_frames, 1)
            span_limit = min(total_frames, max(24, int((fps_val if 1.0 < fps_val <= 120.0 else 24.0) * 2.0))) if total_frames > 0 else 0
            sample_positions = self._sample_positions(span_limit if span_limit > 0 else total_frames, max_samples)

            face_hits = 0
            vehicle_hits = 0
            sampled_frames = 0
            cur_idx = 0

            for frame_index in sample_positions:
                while cur_idx < frame_index:
                    if not cap.grab():
                        break
                    cur_idx += 1
                ok, frame = cap.read()
                cur_idx += 1
                if not ok or frame is None:
                    continue
                target_w = min(640, self.settings.inside_width if expected_stream == "inside" else self.settings.outside_width)
                target_h = max(2, int(round(frame.shape[0] * (target_w / max(frame.shape[1], 1))))) if frame.shape[1] > target_w else frame.shape[0]
                if (frame.shape[1], frame.shape[0]) != (target_w, target_h):
                    frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                sampled_frames += 1
                if expected_stream == "inside":
                    if self._frame_has_face(frame):
                        face_hits += 1
                    elif face_hits == 0 and vehicle_hits == 0:
                        if self._frame_has_vehicle(frame):
                            vehicle_hits += 1
                elif expected_stream == "outside":
                    if self._frame_has_vehicle(frame):
                        vehicle_hits += 1
                    elif vehicle_hits == 0 and face_hits == 0:
                        if self._frame_has_face(frame):
                            face_hits += 1
                else:
                    if self._frame_has_face(frame):
                        face_hits += 1
                    if self._frame_has_vehicle(frame):
                        vehicle_hits += 1

            validation["sampled_frames"] = sampled_frames
            if sampled_frames == 0:
                validation["warning"] = f"{expected_stream.title()} source did not yield frames for validation."
                validation["summary"] = validation["warning"]
                return validation

            face_ratio = face_hits / sampled_frames
            vehicle_ratio = vehicle_hits / sampled_frames
            scene, confidence = self._classify_scene(face_ratio, vehicle_ratio, expected_stream)

            validation["scene"] = scene
            validation["confidence"] = round(confidence, 3)
            validation["face_ratio"] = round(face_ratio, 3)
            validation["vehicle_ratio"] = round(vehicle_ratio, 3)
            validation["warning"] = self._scene_warning(expected_stream, scene, confidence)
            validation["summary"] = (
                f"Scene looks {scene} | face frames {face_hits}/{sampled_frames} | "
                f"vehicle frames {vehicle_hits}/{sampled_frames}"
            )
            return validation
        finally:
            cap.release()

    @staticmethod
    def _sample_positions(total_frames: int, max_samples: int) -> list[int]:
        if total_frames <= 0:
            return list(range(max_samples))
        if total_frames <= max_samples:
            return list(range(total_frames))
        last_index = max(total_frames - 1, 1)
        return sorted({int((last_index * idx) / max(max_samples - 1, 1)) for idx in range(max_samples)})

    def _frame_has_face(self, frame: np.ndarray) -> bool:
        mesh_src = frame
        if frame.shape[1] > 480:
            scaled_h = max(2, int(round(frame.shape[0] * (480.0 / float(frame.shape[1])))))
            mesh_src = cv2.resize(frame, (480, scaled_h), interpolation=cv2.INTER_AREA)
        rgb_frame = cv2.cvtColor(mesh_src, cv2.COLOR_BGR2RGB)
        with self._inside_infer_lock:
            results = self._inside_monitor._face_mesh.process(rgb_frame)
        return bool(results.multi_face_landmarks)

    def _frame_has_vehicle(self, frame: np.ndarray) -> bool:
        if self._outside_monitor.model is None:
            return False
        with self._outside_infer_lock:
            inference = self._outside_monitor.model.predict(
                source=frame,
                conf=max(self.settings.yolo_confidence, 0.25),
                iou=self.settings.yolo_iou,
                imgsz=min(self.settings.yolo_imgsz, 416),
                device=self.settings.yolo_device,
                half=self.settings.yolo_half and self.settings.yolo_device != "cpu",
                verbose=False,
                classes=list(VEHICLE_CLASS_IDS),
            )
            self._outside_warmed = True
        if not inference:
            return False
        boxes = inference[0].boxes
        if boxes is None or len(boxes) == 0:
            return False
        xyxy_values = boxes.xyxy.int().cpu().tolist() if boxes.xyxy is not None else []
        frame_area = max(frame.shape[0] * frame.shape[1], 1)
        min_box_area = min(self.settings.min_vehicle_box_area, max(250, int(frame_area * 0.0006)))
        for x1, y1, x2, y2 in xyxy_values:
            box_area = max((x2 - x1), 0) * max((y2 - y1), 0)
            if box_area >= min_box_area:
                return True
        return False

    def _classify_scene(
        self,
        face_ratio: float,
        vehicle_ratio: float,
        expected_stream: str = "",
    ) -> tuple[str, float]:
        face_threshold = self.settings.upload_validation_min_face_ratio
        vehicle_threshold = self.settings.upload_validation_min_vehicle_ratio

        has_face = face_ratio >= face_threshold
        has_vehicles = vehicle_ratio >= vehicle_threshold

        if expected_stream == "inside":
            # For inside cabin stream, detecting the driver's face is the primary validation signal.
            # Even if other vehicles are visible through windows/windshield, it is still a valid cabin stream.
            if has_face:
                return "cabin", face_ratio
            if has_vehicles and face_ratio < 0.2:
                return "road", vehicle_ratio
            if has_vehicles:
                return "mixed", vehicle_ratio
            return "unclear", max(face_ratio, vehicle_ratio)

        if expected_stream == "outside":
            # For outside road stream, vehicle/traffic detection is the primary validation signal.
            if has_vehicles and not has_face:
                return "road", vehicle_ratio
            if has_face and face_ratio > vehicle_ratio:
                return "cabin", face_ratio
            if has_vehicles:
                return "road", vehicle_ratio
            return "unclear", max(face_ratio, vehicle_ratio)

        if has_face and not has_vehicles:
            return "cabin", face_ratio
        if has_vehicles and not has_face:
            return "road", vehicle_ratio
        if has_face and has_vehicles:
            return "mixed", max(face_ratio, vehicle_ratio)
        return "unclear", max(face_ratio, vehicle_ratio)

    @staticmethod
    def _scene_warning(expected_stream: str, scene: str, confidence: float) -> str:
        if expected_stream == "inside" and scene == "road":
            return "Inside upload appears to be road footage. Check whether the streams were swapped."
        if expected_stream == "outside" and scene == "cabin":
            return "Outside upload appears to be cabin footage. Check whether the streams were swapped."
        if scene == "mixed":
            return "Scene has mixed visual cues. Review stream assignment if unexpected."
        if scene == "unclear" and confidence < 0.2:
            return "Scene validation is low confidence. Results may depend on camera angle or lighting."
        return ""
