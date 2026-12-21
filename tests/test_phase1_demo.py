"""Synthetic regression tests only; no claim of real-world camera accuracy."""
import atexit
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

_root = Path(tempfile.mkdtemp(prefix="driveguardian_phase1_"))
atexit.register(shutil.rmtree, _root, ignore_errors=True)
os.environ.update(DB_PATH=str(_root / "default.db"), SNAPSHOT_DIR=str(_root / "events"),
                  UPLOAD_DIR=str(_root / "uploads"), YOLO_CONFIG_DIR=str(_root / "yolo"),
                  MPLCONFIGDIR=str(_root / "mpl"), INSIDE_SOURCE="invalid_inside", OUTSIDE_SOURCE="invalid_outside")
import cv2
import numpy as np
from app.config import Settings
from app.core.feed_health import assess_frame
from app.core.state import InsideState, OutsideState, FusedState
from app.fusion.risk_engine import RiskEngine
from app.models.inside_monitor import InsideMonitor
from app.services.system_service import DualStreamService
from app.storage.event_store import EventStore
from scripts.benchmark_replay import match_alerts, run_clip


class PhaseOneDemoTests(unittest.TestCase):
    def test_degraded_image_reasons_and_clear_image(self):
        black = np.zeros((180, 320, 3), np.uint8)
        white = np.full((180, 320, 3), 255, np.uint8)
        rng = np.random.default_rng(23)
        sharp = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
        scene = np.full((180, 320, 3), 40, np.uint8)
        scene[35:145, 60:260] = 200
        blur = cv2.GaussianBlur(scene, (31, 31), 0)
        self.assertIn("obstruction", assess_frame(black).reason)
        self.assertIn("glare", assess_frame(white).reason)
        self.assertIn("blur", assess_frame(blur).reason)
        self.assertEqual(assess_frame(sharp).status, "ok")
        self.assertIn("not guaranteed", assess_frame(sharp).reason)

    def test_degraded_stream_suppresses_detector_and_dependent_fusion(self):
        class Dummy:
            def __init__(self): self.calls = 0; self.resets = 0
            def reset(self): self.resets += 1
            def analyze(self, frame, timestamp=None):
                self.calls += 1
                return SimpleNamespace(frame=frame, state=InsideState(available=True, status="Drowsy", face_detected=True))
        svc = DualStreamService.__new__(DualStreamService)
        svc._inside_monitor = Dummy(); svc._outside_monitor = Dummy()
        svc._degraded_latched = {"inside": False, "outside": False}
        blocked = np.zeros((180, 320, 3), dtype=np.uint8)
        result, health = svc._analyze_quality_checked("inside", blocked, 1.0)
        svc._analyze_quality_checked("inside", blocked, 2.0)
        self.assertFalse(result.state.available)
        self.assertEqual(svc._inside_monitor.calls, 0)
        self.assertEqual(svc._inside_monitor.resets, 1)
        fused = RiskEngine(Settings()).evaluate(result.state, OutsideState(available=True, traffic_level="Clear"))
        self.assertEqual(fused.level, "Partial")
        self.assertIn("Partial", fused.category)
        self.assertTrue(any("obstruction" in r for r in fused.reasons))
        self.assertFalse(any("drowsy" in r.lower() for r in fused.reasons))
        sharp = np.random.default_rng(42).integers(0, 256, (180, 320, 3), dtype=np.uint8)
        svc._analyze_quality_checked("inside", sharp, 3.0)
        self.assertEqual(svc._inside_monitor.calls, 1)

    def test_phone_duration_uses_time_and_resets_on_gap(self):
        m = InsideMonitor.__new__(InsideMonitor)
        m._phone_started_at = m._phone_last_at = None
        self.assertEqual(m._phone_duration(True, 10.0), 0.0)
        self.assertEqual(m._phone_duration(True, 11.5), 1.5)
        self.assertEqual(m._phone_duration(True, 12.0), 2.0)
        self.assertEqual(m._phone_duration(False, 12.1), 0.0)
        self.assertEqual(m._phone_duration(True, 13.0), 0.0)
        self.assertEqual(m._phone_duration(True, 17.0), 0.0)
        self.assertEqual(m._phone_duration(True, 16.0), 0.0)

    def test_private_timeline_persists_without_snapshots(self):
        d = Path(tempfile.mkdtemp(dir=_root))
        cfg = Settings(db_path=d/'events.db', snapshot_dir=d/'images', upload_dir=d/'uploads', high_event_cooldown_sec=0, event_snapshots_enabled=False)
        store = EventStore(cfg)
        timeline = [{"timestamp": "2026-01-01T00:00:00Z", "level": "High", "reasons": ["test signal"]}]
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        store.enqueue_event(FusedState(level="High", score=70, reasons=["test signal"]), InsideState(), OutsideState(), image, image, timeline)
        self.assertTrue(store.flush_and_stop())
        events = store.fetch_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["replay"], timeline)
        self.assertEqual(list(cfg.snapshot_dir.glob("*.jpg")), [])
        self.assertTrue(events[0]["inside_snapshot_url"].startswith("data:image/svg+xml"))

    def test_matching_and_nonexhaustive_labels(self):
        result = match_alerts([(1, 2), (4, 5)], [1.3, 3.0], 6, True)
        self.assertEqual((result["hits"], result["misses"], result["false_alerts"]), (1, 1, 1))
        self.assertEqual(result["alert_latency_sec"], [0.3])
        self.assertIsNone(match_alerts([(1, 2)], [3.0], 6, False)["false_alerts"])

    def test_labeled_video_replay_pipeline_synthetic(self):
        d = Path(tempfile.mkdtemp(dir=_root))
        rng = np.random.default_rng(123)
        for name in ("in.avi", "out.avi"):
            writer = cv2.VideoWriter(str(d/name), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
            self.assertTrue(writer.isOpened())
            for _ in range(30): writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
            writer.release()
        class FakeInside:
            def reset(self): pass
            def analyze(self, frame, timestamp=None):
                hazard = 1 <= timestamp < 2 or timestamp >= 2.5
                return SimpleNamespace(state=InsideState(available=True, face_detected=True, status="Drowsy" if hazard else "Awake"))
        class FakeOutside:
            def reset(self): pass
            def analyze(self, frame, timestamp=None):
                hazard = 1 <= timestamp < 2 or timestamp >= 2.5
                return SimpleNamespace(state=OutsideState(available=True, traffic_level="Low", close_vehicle=hazard))
        cfg = Settings(inside_width=64, inside_height=48, outside_width=64, outside_height=48,
                       risk_smoothing_window=1, high_persistence_frames=1, critical_persistence_frames=1)
        clip = {"inside_video":"in.avi", "outside_video":"out.avi", "condition":"synthetic", "exhaustive":True,
                "events":[{"start_sec":1.0, "end_sec":2.0}]}
        result = run_clip(clip, d, cfg, FakeInside(), FakeOutside(), 2.0)
        self.assertEqual((result["hits"], result["misses"], result["false_alerts"]), (1, 0, 1))
        self.assertEqual(result["median_alert_latency_sec"], 0.0)
        self.assertEqual(result["sample_count"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
