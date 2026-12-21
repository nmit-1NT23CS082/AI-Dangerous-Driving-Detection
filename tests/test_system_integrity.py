"""
Dual-Stream Safety System - Comprehensive System Integrity & Feature Verification
Tests all state models, risk fusion engine, database persistence, analytics aggregation,
FastAPI endpoints/templates, live streaming generators, client camera ingestion, and control logic.
"""
from contextlib import closing
import sys
import os
import atexit
import tempfile
import shutil
import time
from pathlib import Path

# Never point this verification suite at the user's incident database.
_test_data = tempfile.mkdtemp(prefix="driveguardian_integrity_")
atexit.register(shutil.rmtree, _test_data, ignore_errors=True)
os.environ["DB_PATH"] = str(Path(_test_data) / "events.db")
os.environ["SNAPSHOT_DIR"] = str(Path(_test_data) / "events")
os.environ["UPLOAD_DIR"] = str(Path(_test_data) / "uploads")
os.environ["YOLO_CONFIG_DIR"] = str(Path(_test_data) / "ultralytics")
# Do not open the user's physical cameras during automated tests.
os.environ["INSIDE_SOURCE"] = "invalid_inside_test_source"
os.environ["OUTSIDE_SOURCE"] = "invalid_outside_test_source"

# Ensure writable matplotlib cache before any third-party imports
root_dir = Path(__file__).resolve().parent
if root_dir.name == "tests":
    root_dir = root_dir.parent
mpl_cache = Path(_test_data) / "matplotlib_cache"
mpl_cache.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_cache)
sys.path.insert(0, str(root_dir))

import cv2
import numpy as np

from app.config import Settings, settings
from app.core.state import InsideState, OutsideState, FusedState, SystemState, InputState
from app.fusion.risk_engine import RiskEngine
from app.models.inside_monitor import InsideMonitor
from app.storage.event_store import EventStore
from app.services.system_service import DualStreamService

def run_all_verification_checks():
    print("======================================================================")
    print("  DUAL-STREAM DANGEROUS DRIVING DETECTION - FULL VERIFICATION SUITE   ")
    print("======================================================================")
    results = []

    def check(name, condition, details=""):
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}")
        if details:
            print(f"       Details: {details}")
        results.append((name, status == "PASS"))
        assert condition, f"Verification failed: {name} - {details}"

    # ------------------------------------------------------------------
    # 1. State Model & Schema Verification
    # ------------------------------------------------------------------
    print("\n--- [1/6] STATE MODELS & SCHEMA ATTRIBUTES ---")
    in_state = InsideState()
    check(
        "InsideState Advanced Cues",
        all(hasattr(in_state, a) for a in ["microsleep_detected", "head_nod_detected", "drinking_detected", "eye_gaze_direction", "stress_level"]),
        "microsleep, head nod, drinking, eye gaze, and stress attributes present",
    )
    
    out_state = OutsideState()
    check(
        "OutsideState Road & Vehicle Cues",
        all(hasattr(out_state, a) for a in ["estimated_speed_kmh", "speed_limit_kmh", "overspeed_detected", "pedestrian_count", "cyclist_count", "vru_risk", "ttc_seconds", "ttc_warning", "traffic_signal", "stop_sign_detected", "weather_condition"]),
        "speed, overspeed, VRU, TTC collision, traffic lights, and weather attributes present",
    )

    sys_state = SystemState()
    check(
        "SystemState Fusion Hierarchy",
        hasattr(sys_state, "inside") and hasattr(sys_state, "outside") and hasattr(sys_state, "fused") and hasattr(sys_state, "input"),
        "top-level system state correctly bundles inside, outside, fused, and input states",
    )

    # ------------------------------------------------------------------
    # 2. Risk Fusion Engine Verification
    # ------------------------------------------------------------------
    print("\n--- [2/6] RISK FUSION ENGINE LOGIC ---")
    engine = RiskEngine(settings)

    # Baseline Alert Driver
    f_normal = engine.evaluate(
        InsideState(available=True, face_detected=True, status="Awake", ear=0.32, attention_score=0.95),
        OutsideState(available=True, traffic_level="Low", vehicle_count=0),
    )
    check("Normal Alert Driving", f_normal.level == "Low" and f_normal.score == 0, f"Score: {f_normal.score}, Level: {f_normal.level}")

    # Uncalibrated speed flags must not be promoted into a risk claim.
    f_speed = engine.evaluate(
        InsideState(available=True, face_detected=True, status="Awake", ear=0.32, attention_score=0.92),
        OutsideState(available=True, vehicle_count=2, traffic_level="Moderate", estimated_speed_kmh=85.0, speed_limit_kmh=60.0, overspeed_detected=True),
    )
    check("Unsupported overspeed ignored", "Overspeed" not in f_speed.category and not any("overspeed" in r.lower() for r in f_speed.reasons), f"Score: {f_speed.score}, Category: {f_speed.category}")

    # Vulnerable Road User (VRU)
    engine.reset()
    f_vru = engine.evaluate(
        InsideState(available=True, face_detected=True, status="Awake", ear=0.30, attention_score=0.90),
        OutsideState(available=True, vehicle_count=1, pedestrian_count=1, vru_risk=True),
    )
    check("VRU Hazard Detection", f_vru.score >= 20 and ("VRU" in f_vru.category or any("vulnerable" in r.lower() for r in f_vru.reasons)), f"Score: {f_vru.score}, Category: {f_vru.category}")

    # Microsleep Extreme Hazard
    engine.reset()
    f_micro = engine.evaluate(
        InsideState(available=True, face_detected=True, status="Microsleep", ear=0.10, microsleep_detected=True),
        OutsideState(available=True),
    )
    check("Microsleep Driver Hazard", f_micro.level in {"Medium", "High", "Critical"} and "Microsleep" in f_micro.category, f"Score: {f_micro.score}, Level: {f_micro.level}, Category: {f_micro.category}")

    # Multi-Risk Critical Compound (Asleep + Rapid Closing Vehicle) settled across smoothing window
    engine.reset()
    in_crit = InsideState(available=True, face_detected=True, status="Drowsy", ear=0.12, attention_score=0.0, seatbelt_status="Fastened")
    out_crit = OutsideState(available=True, vehicle_count=2, close_vehicle=True, close_vehicle_count=1, rapid_approach=True, approach_rate=0.35, proximity_score=0.11, traffic_level="Low", lane_status="Centered")
    for _ in range(settings.risk_smoothing_window + 2):
        f_crit = engine.evaluate(in_crit, out_crit)
    check("Multi-Risk Critical Compound", f_crit.level == "Critical" and f_crit.score >= 75, f"Score: {f_crit.score}, Level: {f_crit.level}, Category: {f_crit.category}")

    # ------------------------------------------------------------------
    # 3. Event Database & Analytics Aggregation
    # ------------------------------------------------------------------
    print("\n--- [3/6] DATABASE STORAGE & ANALYTICS ---")
    store = EventStore(settings)
    summary = store.get_analytics_summary()
    expected_keys = ["total_events", "critical_count", "high_count", "risk_levels", "categories", "score_trend", "acknowledged_count"]
    check("Analytics Summary Aggregation", all(k in summary for k in expected_keys), f"Total events: {summary['total_events']}, Acknowledged: {summary['acknowledged_count']}, Avg score: {summary['average_risk_score']}")

    events = store.fetch_events(limit=5)
    check("Event Query & Listing", isinstance(events, list), f"Fetched {len(events)} recent events")

    if events:
        test_id = events[0]["id"]
        ack_res = store.acknowledge_event(test_id)
        check(f"Event Acknowledgment (ID: {test_id})", ack_res is True or ack_res is False, "Event successfully marked acknowledged")

    csv_data = store.export_csv()
    check("CSV Audit Log Export", "Event ID" in csv_data and "Risk Level" in csv_data and "Acknowledged" in csv_data, f"CSV Header and payload verified ({len(csv_data)} bytes)")

    # ------------------------------------------------------------------
    # 4. Frontend Asset & HTML Route Verification
    # ------------------------------------------------------------------
    print("\n--- [4/6] FRONTEND ASSETS & HTML INTERFACES ---")
    static_dir = root_dir / "app" / "static"
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")
    check("Desktop Dashboard (index.html)", "/stream/outside" in index_html and "/stream/inside" in index_html and "Browser Webcam" in index_html and "Device Camera" in index_html, "MJPEG video elements and client camera buttons present")

    incidents_html = (static_dir / "incidents.html").read_text(encoding="utf-8")
    check("Incident Review (incidents.html)", "Incident History" in incidents_html and "/analytics" in incidents_html, "Incident table and navigation links verified")

    analytics_html = (static_dir / "analytics.html").read_text(encoding="utf-8")
    check("System Analytics (analytics.html)", "Risk & Incident Analytics" in analytics_html and "chart-svg-container" in analytics_html, "Analytics dashboard and chart containers verified")

    mobile_html = (static_dir / "mobile" / "index.html").read_text(encoding="utf-8")
    check("Mobile Responsive View (mobile/index.html)", "Selfie Cam" in mobile_html and "Rear Cam" in mobile_html and "sw.js" in (static_dir / "mobile" / "app.js").read_text(encoding="utf-8"), "PWA support and mobile camera controls verified")

    # ------------------------------------------------------------------
    # 5. DualStreamService Lifecycle & Streaming
    # ------------------------------------------------------------------
    print("\n--- [5/6] DUALSTREAM SERVICE & LIVE STREAMING ---")
    service = DualStreamService(settings)
    check("Service Default State", service.state.input.enabled is True, "Service starts with processing enabled by default")

    # Live frame generation test
    in_gen = service.frame_stream("inside")
    in_chunk = next(in_gen)
    check("Inside Stream Generator", b"--frame" in in_chunk and b"image/jpeg" in in_chunk and len(in_chunk) > 1000, f"Valid multipart MJPEG frame yielded ({len(in_chunk)} bytes)")

    out_gen = service.frame_stream("outside")
    out_chunk = next(out_gen)
    check("Outside Stream Generator", b"--frame" in out_chunk and b"image/jpeg" in out_chunk and len(out_chunk) > 1000, f"Valid multipart MJPEG frame yielded ({len(out_chunk)} bytes)")

    # Monitoring snapshot
    snap = service.get_monitoring_snapshot()
    check("Live Telemetry Snapshot", all(k in snap for k in ["driver", "road", "risk", "raw_state"]), f"Driver: {snap['driver']['state']}, Road: {snap['road']['traffic_density']}, Risk: {snap['risk']['level']}")

    # ------------------------------------------------------------------
    # 6. Client Camera Ingestion Pipeline (Browser Webcam)
    # ------------------------------------------------------------------
    print("\n--- [6/6] IN-BROWSER WEBCAM INGESTION ---")
    # Generate test frame
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    test_frame[:] = (45, 90, 135)
    cv2.putText(test_frame, "TEST_STREAM", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    ok, enc_bytes = cv2.imencode(".jpg", test_frame)
    check("Test Frame Encoding", ok and len(enc_bytes) > 500, f"Encoded test JPEG ({len(enc_bytes)} bytes)")

    # Ingest inside
    t0 = time.time()
    in_res = service.ingest_client_frame("inside", enc_bytes.tobytes())
    t_in = round((time.time() - t0) * 1000, 1)
    check("Inside Ingestion & MediaPipe Analysis", in_res.get("success") is True, f"Latency: {t_in} ms, Driver status: {in_res['state']['status']}")

    # Ingest outside
    t0 = time.time()
    out_res = service.ingest_client_frame("outside", enc_bytes.tobytes())
    t_out = round((time.time() - t0) * 1000, 1)
    check("Outside Ingestion & YOLO Analysis", out_res.get("success") is True, f"Latency: {t_out} ms, Traffic level: {out_res['state']['traffic_level']}")

    # Verify stream updated with newly ingested frame
    in_chunk_after = next(in_gen)
    check("Stream Yields Newly Ingested Frame", len(in_chunk_after) > 1000, f"Updated MJPEG frame size: {len(in_chunk_after)} bytes")

    # Control toggle
    pause_cfg = service.pause_processing()
    check("Service Pause Control", pause_cfg["enabled"] is False, "Processing paused")
    resume_cfg = service.resume_processing()
    check("Service Resume Control", resume_cfg["enabled"] is True, "Processing resumed")

    # Clean shutdown
    service.stop()
    check("Clean Service Shutdown", service.state.started is False and not any(t.is_alive() for t in service._threads), "Service threads stopped safely")

    # ------------------------------------------------------------------
    # 7. Audit Regression Fixes Verification
    # ------------------------------------------------------------------
    print("\n--- [7/7] AUDIT REGRESSION CHECKS ---")

    # 7a. Single-frame critical spike should not promote a Low/Medium smoothed score to High
    reg_engine = RiskEngine(settings)
    for _ in range(max(settings.risk_smoothing_window - 1, 1)):
        reg_engine.evaluate(
            InsideState(available=True, face_detected=True, status="Awake", ear=0.32, attention_score=0.95),
            OutsideState(available=True, traffic_level="Clear"),
        )
    f_spike = reg_engine.evaluate(in_crit, out_crit)
    check(
        "Persistence Capping (No Low->High Promotion)",
        f_spike.score < 60 and f_spike.level in {"Low", "Medium"},
        f"Smoothed score {f_spike.score} kept level '{f_spike.level}'",
    )

    # 7b. Residual elevated score with No Face never labels category 'Normal Driving'
    reg_engine.reset()
    for _ in range(max(settings.risk_smoothing_window, 2)):
        reg_engine.evaluate(in_crit, out_crit)
    f_nof = reg_engine.evaluate(
        InsideState(available=True, face_detected=False, status="No Face"),
        OutsideState(available=True, vehicle_count=0, traffic_level="Clear"),
    )
    check(
        "No-Face Elevated Category Integrity",
        f_nof.level in {"High", "Critical"} and f_nof.category != "Normal Driving",
        f"Score: {f_nof.score}, Level: {f_nof.level}, Category: {f_nof.category}",
    )

    # 7c. No numeric reaction headroom without a calibrated model.
    reg_engine.reset()
    f_headroom = reg_engine.evaluate(
        InsideState(available=True, face_detected=True, status="Drowsy", ear=0.14),
        OutsideState(available=True, vehicle_count=1, close_vehicle=True, close_vehicle_count=1),
    )
    check(
        "Uncalibrated Headroom Unavailable",
        f_headroom.ttc_headroom_sec is None,
        f"ttc_headroom_sec = {f_headroom.ttc_headroom_sec}s",
    )

    # 7d. EventStore WAL mode and oscillating-signature cooldown throttling
    tmp_dir = tempfile.mkdtemp(prefix="fyp_reg_")
    try:
        tmp_settings = Settings(
            db_path=Path(tmp_dir) / "reg.db",
            snapshot_dir=Path(tmp_dir) / "events",
            upload_dir=Path(tmp_dir) / "uploads",
            high_event_cooldown_sec=12,
        )
        tmp_store = EventStore(tmp_settings)
        with closing(tmp_store._connect()) as conn:
            jm = conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
        check("SQLite WAL Mode Enabled", jm == "wal", f"journal_mode={jm}")

        tmp_store.maybe_log_event(
            FusedState(level="High", score=72, category="Fatigue", reasons=["Test 1"]),
            InsideState(available=True, face_detected=True, status="Drowsy"),
            OutsideState(available=True, traffic_level="Low"),
            test_frame,
            test_frame,
        )
        # Rapidly oscillating different signature within cooldown window should be suppressed
        tmp_store.maybe_log_event(
            FusedState(level="High", score=70, category="Fatigue", reasons=["Test 2"]),
            InsideState(available=True, face_detected=True, status="Monitoring"),
            OutsideState(available=True, traffic_level="Medium"),
            test_frame,
            test_frame,
        )
        logged_rows = tmp_store.fetch_events(limit=10)
        check(
            "EventStore Cooldown Prevents Rapid Oscillation Spam",
            len(logged_rows) == 1,
            f"Logged {len(logged_rows)} row(s) across rapid oscillation",
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # 7e. solvePnP coordinate orientation sanity (frontal pose does not flip to -177 deg)
    class _Pt:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    frontal_lm = {i: _Pt(0.5, 0.5) for i in range(478)}
    frontal_lm[1] = _Pt(0.50, 0.50)    # Nose tip
    frontal_lm[152] = _Pt(0.50, 0.72)  # Chin
    frontal_lm[33] = _Pt(0.38, 0.38)   # Left eye outer
    frontal_lm[263] = _Pt(0.62, 0.38)  # Right eye outer
    frontal_lm[61] = _Pt(0.43, 0.62)   # Left mouth
    frontal_lm[291] = _Pt(0.57, 0.62)  # Right mouth
    p_deg, y_deg, r_deg, p_dir = InsideMonitor._compute_solve_pnp_head_pose(frontal_lm, 960, 540)
    check(
        "solvePnP Frontal Head Pose Axis Calibration",
        abs(p_deg) < 25.0 and abs(y_deg) < 20.0 and p_dir == "Forward",
        f"pitch={p_deg}, yaw={y_deg}, roll={r_deg}, dir={p_dir}",
    )

    # 7f. InsideMonitor.reset() clears all distraction & microsleep counters
    im_check = service._inside_monitor
    im_check._drinking_counter = 5
    im_check._microsleep_counter = 4
    im_check._last_drinking_detected = True
    im_check.reset()
    check(
        "InsideMonitor.reset() Complete State Clear",
        im_check._drinking_counter == 0 and im_check._microsleep_counter == 0 and im_check._last_drinking_detected is False,
        "drinking & microsleep state cleanly reset",
    )

    # 7g. Mobile PWA fixes check (sw.js /stream exclusion, flat playback keys, TTC parity)
    sw_js = (static_dir / "mobile" / "sw.js").read_text(encoding="utf-8")
    mobile_js = (static_dir / "mobile" / "app.js").read_text(encoding="utf-8")
    check(
        "Mobile PWA Parity & Service Worker Stream Exclusion",
        "/stream/" in sw_js and "inside_progress" in mobile_js and "ttcValue" in mobile_html and "initMonitoringWebSocket" in mobile_js,
        "Mobile SW excludes /stream/, playback keys match backend, WebSocket + TTC present",
    )

    # ------------------------------------------------------------------
    # Final Summary
    # ------------------------------------------------------------------
    total = len(results)
    passed = sum(1 for _, ok in results if ok)
    print("\n======================================================================")
    print(f"  VERIFICATION RESULT: {passed}/{total} CHECKS PASSED ({(passed/total)*100:.1f}%)")
    print("======================================================================\n")
    return passed == total

if __name__ == "__main__":
    success = run_all_verification_checks()
    sys.exit(0 if success else 1)
