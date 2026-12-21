"""Local-only regression tests. All database and snapshot writes use a temporary directory."""
import atexit
import os
import queue
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_root = Path(tempfile.mkdtemp(prefix="driveguardian_safety_"))
atexit.register(shutil.rmtree, _root, ignore_errors=True)
os.environ.update(DB_PATH=str(_root / "default.db"), SNAPSHOT_DIR=str(_root / "default_events"),
                  UPLOAD_DIR=str(_root / "uploads"), YOLO_CONFIG_DIR=str(_root / "yolo"),
                  MPLCONFIGDIR=str(_root / "mpl"))

import cv2
import numpy as np
from app.config import Settings
from app.core.state import InsideState, OutsideState, FusedState, SystemState
from app.fusion.risk_engine import RiskEngine
from app.models.outside_monitor import OutsideMonitor
from app.services.system_service import DualStreamService
from app.storage.event_store import EventStore
from app.main import _local_request_allowed, app


def _asgi_request(method: str, path: str, headers: dict[str, str] | None = None, body: bytes = b""):
    import asyncio
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = 500
    resp_headers: dict[str, str] = {}
    resp_chunks: list[bytes] = []

    async def send(msg):
        nonlocal status_code
        if msg["type"] == "http.response.start":
            status_code = msg["status"]
            for k, v in msg.get("headers", []):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif msg["type"] == "http.response.body":
            resp_chunks.append(msg.get("body", b""))

    parsed_path, _, query = path.partition("?")
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": parsed_path,
        "raw_path": parsed_path.encode("latin-1"),
        "query_string": query.encode("latin-1"),
        "headers": raw_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    asyncio.run(app(scope, receive, send))
    return status_code, resp_headers, b"".join(resp_chunks)


class SafetyRegressions(unittest.TestCase):
    def test_unavailable_and_partial_observation(self):
        engine = RiskEngine(Settings())
        fused = engine.evaluate(InsideState(), OutsideState())
        self.assertEqual((fused.level, fused.category, fused.confidence), ("Unavailable", "Incomplete Monitoring", 0.0))
        self.assertIsNone(fused.ttc_headroom_sec)
        fused = engine.evaluate(InsideState(available=True, face_detected=True, status="Drowsy"), OutsideState())
        self.assertNotEqual(fused.level, "Low")
        self.assertLessEqual(fused.confidence, 0.4)
        self.assertIsNone(fused.ttc_headroom_sec)
        # Stale attributes must not contribute to risk.
        fused = engine.evaluate(InsideState(available=False, status="Drowsy", perclos=100), OutsideState())
        self.assertEqual(fused.score, 0)

    def test_unsupported_overspeed_is_not_a_hazard(self):
        result = RiskEngine(Settings()).evaluate(
            InsideState(available=True, face_detected=True, status="Awake"),
            OutsideState(available=True, overspeed_detected=True, estimated_speed_kmh=100))
        self.assertFalse(any("overspeed" in x.lower() for x in result.reasons))
        self.assertNotIn("Overspeed", result.category)

    def test_growth_is_per_second_and_resets_on_discontinuity(self):
        monitor = OutsideMonitor.__new__(OutsideMonitor)
        monitor._track_area_history = {}
        for t, area in [(0, 0.1), (0.5, 0.11), (1, 0.12)]:
            fast = monitor._compute_approach_rate(1, area, t)
        for t, area in [(0, 0.1), (1, 0.11), (2, 0.12)]:
            slow = monitor._compute_approach_rate(2, area, t)
        self.assertAlmostEqual(fast, slow * 2, places=3)
        self.assertEqual(monitor._compute_approach_rate(1, 0.13, 10), 0)

    def test_stale_and_misaligned_frames_are_excluded(self):
        svc = DualStreamService.__new__(DualStreamService)
        svc.settings = Settings()
        svc.state = SystemState()
        svc.state.input.enabled = True
        svc.state.input.mode = "recorded"
        svc.state.inside = InsideState(available=True, face_detected=True, status="Awake")
        svc.state.outside = OutsideState(available=True, traffic_level="Clear")
        svc._playback_started_at = 90
        svc._recorded_durations = {"inside": 50, "outside": 50}
        svc._frame_times = {"inside": 99.5, "outside": 99.5}
        svc._media_times = {"inside": 9.0, "outside": 10.0}
        with patch("app.services.system_service.time.perf_counter", return_value=100):
            inside, outside = svc._effective_states_locked()
            self.assertFalse(inside.available)
            self.assertTrue(outside.available)
            svc._media_times["inside"] = 9.8
            self.assertTrue(all(s.available for s in svc._effective_states_locked()))
            svc._frame_times["outside"] = 90
            self.assertFalse(svc._effective_states_locked()[1].available)
            svc._frame_times["outside"] = 99.5
            svc._recorded_durations["outside"] = 9
            self.assertFalse(svc._effective_states_locked()[1].available)

    def test_recorded_clips_share_clock_and_do_not_loop_independently(self):
        d = Path(tempfile.mkdtemp(dir=_root))
        paths = []
        for name, frames in (("inside", 144), ("outside", 96)):
            path = d / f"{name}.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
            self.assertTrue(writer.isOpened())
            rng = np.random.default_rng(41)
            for i in range(frames):
                writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
            writer.release()
            paths.append(str(path))

        class DummyInside:
            def __init__(self, settings): pass
            def reset(self): pass
            def analyze(self, frame, timestamp=None):
                time.sleep(0.02)
                return SimpleNamespace(frame=frame, state=InsideState(available=True, face_detected=True, status="Awake"))
        class DummyOutside:
            model = None
            def __init__(self, settings): pass
            def reset(self): pass
            def analyze(self, frame, timestamp=None):
                time.sleep(0.10)
                return SimpleNamespace(frame=frame, state=OutsideState(available=True, traffic_level="Clear"))
        cfg = Settings(db_path=d / "db", snapshot_dir=d / "events", upload_dir=d / "uploads",
                       inside_source="invalid_inside", outside_source="invalid_outside",
                       inside_width=64, inside_height=48, outside_width=64, outside_height=48)
        with patch("app.services.system_service.InsideMonitor", DummyInside), patch("app.services.system_service.OutsideMonitor", DummyOutside):
            svc = DualStreamService(cfg)
            svc._build_recorded_validation_bundle = lambda *args: svc._empty_validation_bundle()
            svc.start()
            try:
                svc.configure_inputs("recorded", *paths)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    snapshot = svc.get_state()
                    if snapshot["inside"]["available"] and snapshot["outside"]["available"]:
                        break
                    time.sleep(0.05)
                self.assertTrue(snapshot["inside"]["available"] and snapshot["outside"]["available"])
                with svc._lock:
                    self.assertLessEqual(abs(svc._media_times["inside"] - svc._media_times["outside"]), cfg.recorded_max_skew_seconds)
                svc.pause_processing()
                paused_offset = svc._playback_offset
                time.sleep(0.5)
                svc.resume_processing()
                self.assertLess(abs((time.perf_counter() - svc._playback_started_at) - paused_offset), 0.2)
                # Move the shared clock past the shorter clip, without waiting eight seconds.
                with svc._lock:
                    svc._playback_started_at = time.perf_counter() - 8.2
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    snapshot = svc.get_state()
                    if snapshot["inside"]["available"] and not snapshot["outside"]["available"]:
                        break
                    time.sleep(0.05)
                self.assertTrue(snapshot["inside"]["available"])
                self.assertFalse(snapshot["outside"]["available"])
                self.assertNotEqual(snapshot["fused"]["level"], "Low")
            finally:
                svc.stop()

    def test_local_request_policy(self):
        client = SimpleNamespace(host="127.0.0.1")
        self.assertTrue(_local_request_allowed(client, {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"}))
        self.assertFalse(_local_request_allowed(SimpleNamespace(host="192.0.2.1"), {"host": "127.0.0.1:8000"}))
        self.assertFalse(_local_request_allowed(client, {"host": "evil.example"}))
        self.assertFalse(_local_request_allowed(client, {"host": "localhost:8000", "origin": "https://evil.example"}))
        self.assertFalse(_local_request_allowed(client, {"host": "localhost:8000", "x-forwarded-for": "192.0.2.1"}))
        self.assertFalse(_local_request_allowed(client, {"host": "127.0.0.1:8000", "referer": "https://evil.example/form"}, method="POST"))
        self.assertFalse(_local_request_allowed(client, {"host": "127.0.0.1:8000", "sec-fetch-site": "same-site"}, method="POST"))
        self.assertFalse(_local_request_allowed(client, {"host": "127.0.0.1:8000", "content-type": "application/x-www-form-urlencoded"}, method="POST"))
        self.assertTrue(_local_request_allowed(client, {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000", "sec-fetch-site": "same-origin", "content-type": "application/json"}, method="POST"))

    def test_security_headers_and_favicon(self):
        status, hdrs, _ = _asgi_request("GET", "/", headers={"host": "127.0.0.1:8000"})
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("x-content-type-options"), "nosniff")
        self.assertEqual(hdrs.get("x-frame-options"), "DENY")
        self.assertIn("script-src 'self'", hdrs.get("content-security-policy", ""))
        self.assertIn("no-store", hdrs.get("cache-control", ""))
        sw_status, sw_hdrs, _ = _asgi_request("GET", "/static/mobile/sw.js", headers={"host": "127.0.0.1:8000"})
        self.assertEqual(sw_status, 200)
        self.assertEqual(sw_hdrs.get("service-worker-allowed"), "/")
        fav_status, _, _ = _asgi_request("GET", "/favicon.ico", headers={"host": "127.0.0.1:8000"})
        self.assertIn(fav_status, (200, 204))

    def test_recorded_path_traversal_and_invalid_upload_rejected(self):
        import json
        headers = {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000", "content-type": "application/json"}
        st_rec, _, _ = _asgi_request("POST", "/api/input-config", headers=headers, body=json.dumps({"mode": "recorded", "inside_source": "../.env", "outside_source": ""}).encode())
        self.assertEqual(st_rec, 400)
        st_live, _, _ = _asgi_request("POST", "/api/input-config", headers=headers, body=json.dumps({"mode": "live", "inside_source": "../.env", "outside_source": "1"}).encode())
        self.assertEqual(st_live, 400)
        st_up, _, _ = _asgi_request(
            "POST",
            "/api/upload/inside?filename=fake.mp4",
            headers={"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000", "content-type": "application/octet-stream"},
            body=b"not a real video file",
        )
        self.assertEqual(st_up, 400)

    def test_configure_inputs_clears_stale_encoded_frames(self):
        svc = DualStreamService.__new__(DualStreamService)
        svc.settings = Settings(upload_dir=_root / "uploads_stale")
        svc.state = SystemState()
        svc._lock = __import__("threading").Lock()
        svc._frame_cond = __import__("threading").Condition(svc._lock)
        svc._inside_infer_lock = __import__("threading").Lock()
        svc._outside_infer_lock = __import__("threading").Lock()
        svc._inside_monitor = SimpleNamespace(reset=lambda: None)
        svc._outside_monitor = SimpleNamespace(reset=lambda: None)
        svc._risk_engine = RiskEngine(svc.settings)
        svc._event_store = SimpleNamespace(version=0, status=lambda: {"ok": True}, enqueue_event=lambda **kw: None)
        svc._encoded_jpegs = {"inside": b"STALE_JPEG", "outside": b"STALE_JPEG"}
        svc._frame_ids = {"inside": 5, "outside": 5}
        svc._source_versions = {"inside": 1, "outside": 1}
        svc._config_version = 0
        svc._ended_streams = {"inside": True, "outside": True}
        svc._frame_times = {"inside": 10.0, "outside": 10.0}
        svc._media_times = {"inside": 1.0, "outside": 1.0}
        svc._recorded_durations = {"inside": 4.0, "outside": 4.0}
        svc._feed_health = {"inside": {}, "outside": {}}
        svc._degraded_latched = {"inside": False, "outside": False}
        svc._replay_buffer = __import__("collections").deque(maxlen=24)
        svc._last_replay_sample = 0.0
        svc._last_client_frame_time = {"inside": 0.0, "outside": 0.0}
        svc._pending_uploaded_sources = {"inside": "", "outside": ""}
        svc._recorded_validation = svc._empty_validation_bundle()
        svc._last_availability = None
        svc.configure_inputs("live", "0", "1", restrict_paths=True)
        self.assertNotEqual(svc._encoded_jpegs["inside"], b"STALE_JPEG")
        self.assertEqual(svc._frame_ids["inside"], 6)
        self.assertEqual(svc._ended_streams, {"inside": False, "outside": False})

    def make_store(self):
        d = Path(tempfile.mkdtemp(dir=_root))
        return EventStore(Settings(db_path=d / "db.sqlite", snapshot_dir=d / "events", upload_dir=d / "uploads", high_event_cooldown_sec=0, event_snapshots_enabled=True))

    def test_incident_retries_and_drains_without_duplicates(self):
        store = self.make_store()
        original = store._persist_event
        attempts = []
        def flaky(*args):
            attempts.append(1)
            if len(attempts) < 3:
                raise OSError("transient")
            return original(*args)
        store._persist_event = flaky
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        store.enqueue_event(FusedState(level="High", score=70), InsideState(), OutsideState(), img, img)
        self.assertTrue(store.flush_and_stop(timeout=10))
        self.assertEqual(len(attempts), 3)
        self.assertEqual(len(store.fetch_events()), 1)
        self.assertTrue(store.status()["ok"])
        self.assertEqual(len(list(store.settings.snapshot_dir.glob("*.jpg"))), 2)

    def test_partial_snapshot_failure_rolls_back_before_retry(self):
        store = self.make_store()
        original = store._save_snapshot
        calls = []
        def flaky_snapshot(*args):
            calls.append(1)
            if len(calls) == 2:
                raise OSError("snapshot failure")
            return original(*args)
        store._save_snapshot = flaky_snapshot
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        store.enqueue_event(FusedState(level="High", score=70), InsideState(), OutsideState(), img, img)
        self.assertTrue(store.flush_and_stop(timeout=10))
        self.assertEqual(len(store.fetch_events()), 1)
        self.assertEqual(len(list(store.settings.snapshot_dir.glob("*.jpg"))), 2)
        self.assertTrue(store.status()["ok"])

    def test_shutdown_timeout_is_reported_and_writer_retained(self):
        import threading
        store = self.make_store()
        started, release = threading.Event(), threading.Event()
        def slow(*args):
            started.set()
            release.wait(2)
        store._persist_event = slow
        store.enqueue_event(FusedState(level="High", score=70), InsideState(), OutsideState(), None, None)
        self.assertTrue(started.wait(2))
        self.assertFalse(store.flush_and_stop(timeout=0.01))
        self.assertIsNotNone(store._writer_thread)
        self.assertFalse(store.status()["ok"])
        release.set()
        self.assertTrue(store.flush_and_stop(timeout=3))

    def test_permanent_failure_is_visible(self):
        store = self.make_store()
        def fail(*args):
            raise OSError("injected failure")
        store._persist_event = fail
        store.enqueue_event(FusedState(level="High", score=70), InsideState(), OutsideState(), None, None)
        self.assertTrue(store.flush_and_stop(timeout=10))
        self.assertFalse(store.status()["ok"])
        self.assertEqual(store.status()["failed_events"], 1)
        self.assertEqual(len(store.fetch_events()), 0)

    def test_queue_full_is_visible(self):
        store = self.make_store()
        store._write_queue = queue.Queue(maxsize=1)
        store._write_queue.put_nowait("occupied")
        store.enqueue_event(FusedState(level="High", score=70), InsideState(), OutsideState(), None, None)
        self.assertFalse(store.status()["ok"])
        self.assertEqual(store.status()["dropped_events"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
