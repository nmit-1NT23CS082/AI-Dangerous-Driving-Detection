from __future__ import annotations

import asyncio
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import cv2
import numpy as np

from app.config import Settings
from app.core.feed_health import assess_frame_with_features
from app.models.inside_monitor import InsideMonitor
from app.models.outside_monitor import OutsideMonitor
from app.services.system_service import DualStreamService, _LatestCapture
from app.storage.event_store import EventStore


def _asgi_request(
    app,
    method: str,
    path: str,
    *,
    body: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
    query_string: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    """Execute a pure-ASGI HTTP request without external HTTP client deps."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query_string,
        "root_path": "",
        "headers": headers or [(b"host", b"127.0.0.1:8000")],
        "client": ("127.0.0.1", 51234),
        "server": ("127.0.0.1", 8000),
    }
    async def _execute() -> tuple[int, dict[str, str], bytes]:
        sent = False
        done_event = asyncio.Event()
        status_code = 500
        response_headers: dict[str, str] = {}
        chunks: list[bytes] = []

        async def receive():
            nonlocal sent
            if sent:
                await done_event.wait()
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                response_headers.update(
                    {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in message.get("headers", [])}
                )
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done_event.set()

        await app(scope, receive, send)
        return status_code, response_headers, b"".join(chunks)

    return asyncio.run(_execute())


def _create_synthetic_video(path: Path, frames: int = 16, width: int = 320, height: int = 240, road_lanes: bool = False) -> bytes:
    """Create a readable synthetic MJPG AVI video with healthy contrast and optional lane lines."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    try:
        for idx in range(frames):
            img = np.full((height, width, 3), 90, dtype=np.uint8)
            # Textured gradient keeps Laplacian sharpness well above degraded threshold.
            for r in range(0, height, 12):
                cv2.line(img, (0, r), (width - 1, r), (110 + (r % 40), 100, 120), 1)
            cv2.rectangle(img, (20 + (idx % 10) * 4, 30), (90 + (idx % 10) * 4, 80), (210, 180, 90), -1)
            if road_lanes:
                # Upper brighter sky band & lower textured asphalt + dual crisp lane lines.
                img[: height // 2, :] = (175, 165, 150)
                cv2.line(img, (int(width * 0.28), height - 5), (int(width * 0.42), int(height * 0.56)), (245, 245, 245), 4)
                cv2.line(img, (int(width * 0.72), height - 5), (int(width * 0.58), int(height * 0.56)), (0, 230, 245), 4)
            writer.write(img)
    finally:
        writer.release()
    assert path.is_file() and path.stat().st_size > 0, f"Synthetic video creation failed: {path}"
    return path.read_bytes()


class PhaseUpgradesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.mkdtemp(prefix="fyp_phase_test_")
        tmp = Path(cls._tmpdir)
        (tmp / "uploads").mkdir(parents=True, exist_ok=True)
        (tmp / "events").mkdir(parents=True, exist_ok=True)
        cls.test_settings = Settings(
            snapshot_dir=tmp / "events",
            db_path=tmp / "test_events.db",
            upload_dir=tmp / "uploads",
            event_snapshots_enabled=False,
        )
        cls.service = DualStreamService(cls.test_settings)
        cls.inside_clip = tmp / "sample_in.avi"
        cls.outside_clip = tmp / "sample_out.avi"
        cls.inside_bytes = _create_synthetic_video(cls.inside_clip, frames=16, road_lanes=False)
        cls.outside_bytes = _create_synthetic_video(cls.outside_clip, frames=16, road_lanes=True)

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            cls.service.stop()
        except Exception:
            pass
        shutil.rmtree(cls._tmpdir, ignore_errors=True)

    def test_inside_calibration_lifecycle_and_frame_analysis(self) -> None:
        monitor = self.service._inside_monitor
        monitor.reset()
        self.assertEqual(monitor._calibration_target, 0)
        monitor.start_calibration(frames=20)
        self.assertEqual(monitor._calibration_target, 20)

        frame = np.full((480, 640, 3), 110, dtype=np.uint8)
        cv2.circle(frame, (320, 220), 60, (190, 170, 155), -1)
        result = monitor.analyze(frame, timestamp=1.0)
        self.assertEqual(result.frame.shape, (480, 640, 3))
        self.assertIsNotNone(result.state.status)

        monitor.reset()
        self.assertEqual(monitor._calibration_target, 0)

    def test_outside_lane_detection_and_frame_shape(self) -> None:
        monitor = self.service._outside_monitor
        monitor.reset()
        road_img = np.full((540, 960, 3), 70, dtype=np.uint8)
        road_img[:260, :] = (180, 175, 165)
        cv2.line(road_img, (260, 535), (410, 310), (245, 245, 245), 6)
        cv2.line(road_img, (700, 535), (550, 310), (0, 220, 245), 6)

        res1 = monitor.analyze(road_img, timestamp=1.0)
        res2 = monitor.analyze(road_img, timestamp=1.5)
        self.assertEqual(res1.frame.shape, (540, 960, 3))
        self.assertTrue(res2.state.available)
        self.assertIn(
            res2.state.lane_status,
            {"Centered", "Left Drift", "Right Drift", "Weaving", "Sudden Lane Change", "Unmarked", "Unavailable"},
        )

    def test_api_endpoints_and_deduplicated_upload_flow(self) -> None:
        import app.main as main_mod

        original_service = main_mod.service
        main_mod.service = self.service
        try:
            # 1. Upload & SHA-256 deduplication + preflight
            sha_in = hashlib.sha256(self.inside_bytes).hexdigest()
            st, _, raw = _asgi_request(
                main_mod.app,
                "POST",
                "/api/upload/preflight",
                body=json.dumps({"stream_name": "inside", "sha256": sha_in}).encode("utf-8"),
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")],
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            self.assertFalse(json.loads(raw)["found"])

            st, _, raw = _asgi_request(
                main_mod.app,
                "POST",
                "/api/upload/inside",
                query_string=b"filename=test_in.avi",
                body=self.inside_bytes,
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/octet-stream")],
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            up1 = json.loads(raw)
            self.assertIn("path", up1)
            uploaded_path = up1["path"]

            st, _, raw = _asgi_request(
                main_mod.app,
                "POST",
                "/api/upload/preflight",
                body=json.dumps({"stream_name": "inside", "sha256": sha_in}).encode("utf-8"),
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")],
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            pre_hit = json.loads(raw)
            self.assertTrue(pre_hit["found"])
            self.assertEqual(Path(pre_hit["path"]).name, Path(uploaded_path).name)

            st, _, raw = _asgi_request(
                main_mod.app,
                "POST",
                "/api/upload/inside",
                query_string=b"filename=dup_in.avi",
                body=self.inside_bytes,
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/octet-stream")],
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            up2 = json.loads(raw)
            self.assertTrue(up2.get("deduplicated"))
            self.assertEqual(Path(up2["path"]).name, Path(uploaded_path).name)

            # 2. Upload outside clip too & inspect media library
            st, _, raw = _asgi_request(
                main_mod.app,
                "POST",
                "/api/upload/outside",
                query_string=b"filename=test_out.avi",
                body=self.outside_bytes,
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/octet-stream")],
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            out_path = json.loads(raw)["path"]

            st, _, raw = _asgi_request(main_mod.app, "GET", "/api/media-library")
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            lib = json.loads(raw)
            self.assertIn("samples", lib)
            self.assertGreaterEqual(len(lib.get("uploads", [])), 2)

            # 3. Runtime settings GET & POST (speed switch + validation error)
            st, _, raw = _asgi_request(main_mod.app, "GET", "/api/settings")
            self.assertEqual(st, 200)
            initial_cfg = json.loads(raw)
            self.assertIn("outside_profile", initial_cfg)

            st, _, raw = _asgi_request(
                main_mod.app,
                "POST",
                "/api/settings",
                body=json.dumps(
                    {
                        "outside_profile": "speed",
                        "yolo_confidence": 0.42,
                        "ear_threshold": 0.24,
                        "event_snapshots_enabled": False,
                    }
                ).encode("utf-8"),
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")],
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            updated_cfg = json.loads(raw)["settings"]
            self.assertEqual(updated_cfg["outside_profile"], "speed")
            self.assertAlmostEqual(updated_cfg["yolo_confidence"], 0.42, places=2)
            self.assertAlmostEqual(updated_cfg["ear_threshold"], 0.24, places=2)

            st, _, _ = _asgi_request(
                main_mod.app,
                "POST",
                "/api/settings",
                body=json.dumps({"yolo_confidence": 0.99}).encode("utf-8"),
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")],
            )
            self.assertEqual(st, 400)

            # 4. Playback controls & offline Fast Scan
            st, _, raw = _asgi_request(
                main_mod.app,
                "POST",
                "/api/playback",
                body=json.dumps({"speed": 2.0, "loop": True, "seek_sec": 0.5, "replay": True}).encode("utf-8"),
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")],
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            pb = json.loads(raw)["playback"]
            self.assertAlmostEqual(pb["speed"], 2.0, places=2)
            self.assertTrue(pb["loop"])

            st, _, _ = _asgi_request(
                main_mod.app,
                "POST",
                "/api/playback",
                body=json.dumps({"speed": 3.0}).encode("utf-8"),
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")],
            )
            self.assertEqual(st, 400)

            st, _, raw = _asgi_request(
                main_mod.app,
                "POST",
                "/api/recorded/fast-scan",
                body=json.dumps(
                    {
                        "inside_source": uploaded_path,
                        "outside_source": out_path,
                        "sample_hz": 2.0,
                    }
                ).encode("utf-8"),
                headers=[(b"host", b"127.0.0.1:8000"), (b"content-type", b"application/json")],
            )
            self.assertEqual(st, 200, raw.decode("utf-8", errors="replace"))
            scan = json.loads(raw)
            self.assertGreater(scan["duration_sec"], 0.0)
            self.assertGreater(scan["samples_analyzed"], 0)
            self.assertIsInstance(scan["highlights"], list)

            # 5. Calibrate trigger, analytics & ZIP export bundle + mobile HTML parity
            st, _, raw = _asgi_request(main_mod.app, "POST", "/api/calibrate-inside")
            self.assertEqual(st, 200)
            self.assertIn("calibrate", json.loads(raw).get("message", "").lower())

            st, hdrs, zip_bytes = _asgi_request(main_mod.app, "GET", "/api/export-bundle")
            self.assertEqual(st, 200)
            self.assertIn("application/zip", hdrs.get("content-type", ""))
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                names = set(zf.namelist())
                self.assertIn("incidents.csv", names)
                self.assertIn("analytics_summary.json", names)
                self.assertIn("events_timeline.json", names)

            st, _, raw = _asgi_request(main_mod.app, "GET", "/api/analytics")
            self.assertEqual(st, 200)
            an = json.loads(raw)
            self.assertIn("score_trend", an)
            self.assertIn("risk_levels", an)

            st, _, mobile_html = _asgi_request(main_mod.app, "GET", "/mobile")
            self.assertEqual(st, 200)
            text = mobile_html.decode("utf-8")
            for token in ("loadSamplePairBtn", "playbackSeekSlider", "fastScanBtn", "Synced", "calibrateGazeBtn"):
                self.assertIn(token, text)

            st, _, analytics_html = _asgi_request(main_mod.app, "GET", "/analytics")
            self.assertEqual(st, 200)
            a_text = analytics_html.decode("utf-8")
            for token in ("timelineTooltip", "themeToggleBtn", "/api/export-bundle"):
                self.assertIn(token, a_text)
        finally:
            main_mod.service = original_service

    def test_snapshot_resize_compression_and_retention(self) -> None:
        tmp_snap = Path(self._tmpdir) / "snap_test"
        tmp_snap.mkdir(parents=True, exist_ok=True)
        cfg = Settings(
            snapshot_dir=tmp_snap,
            db_path=Path(self._tmpdir) / "snap_test.db",
            upload_dir=Path(self._tmpdir) / "uploads",
            event_snapshots_enabled=True,
            snapshot_retention_max_files=10,
            snapshot_jpeg_quality=72,
        )
        store = EventStore(cfg)
        try:
            rng = np.random.default_rng(7)
            big_frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
            first_name = store._save_snapshot(1, "outside", big_frame)
            self.assertIsNotNone(first_name)
            saved_img = cv2.imread(str(tmp_snap / first_name))
            self.assertIsNotNone(saved_img)
            self.assertEqual(saved_img.shape[:2], (360, 640))

            for idx in range(2, 16):
                store._save_snapshot(idx, "inside", big_frame)
            remaining = list(tmp_snap.glob("event_*.jpg"))
            self.assertLessEqual(len(remaining), 10)
        finally:
            store.flush_and_stop(timeout=3.0)

    def test_feed_health_shared_features_and_zero_copy_no_draw(self) -> None:
        road_img = np.full((540, 960, 3), 75, dtype=np.uint8)
        road_img[:260, :] = (185, 175, 165)
        cv2.line(road_img, (260, 535), (410, 310), (245, 245, 245), 6)
        cv2.line(road_img, (700, 535), (550, 310), (0, 220, 245), 6)

        health, gray_small, mean_lum, lap_var = assess_frame_with_features(road_img)
        self.assertEqual(health.status, "ok")
        self.assertIsNotNone(gray_small)
        self.assertEqual(gray_small.shape, (180, 320))
        self.assertGreater(mean_lum, 0.0)
        self.assertGreaterEqual(lap_var, 10.0)

        out_monitor = self.service._outside_monitor
        out_monitor.reset()
        res_out = out_monitor.analyze(
            road_img,
            timestamp=1.5,
            draw_annotations=False,
            env_metrics=(mean_lum, lap_var),
        )
        self.assertIs(res_out.frame, road_img)
        self.assertTrue(res_out.state.available)

        in_img = np.full((480, 640, 3), 115, dtype=np.uint8)
        in_monitor = self.service._inside_monitor
        in_monitor.reset()
        res_in = in_monitor.analyze(in_img, timestamp=1.5, draw_annotations=False)
        self.assertIs(res_in.frame, in_img)

    def test_latest_capture_and_lazy_viewer_encoding(self) -> None:
        import time as _time

        class _FastFakeCap:
            def __init__(self) -> None:
                self.counter = 0
                self.opened = True

            def isOpened(self) -> bool:
                return self.opened

            def read(self):
                self.counter += 1
                frm = np.full((32, 32, 3), min(self.counter, 250), dtype=np.uint8)
                _time.sleep(0.002)
                return True, frm

            def get(self, _prop: int) -> float:
                return 30.0

            def set(self, _prop: int, _val: float) -> bool:
                return True

            def release(self) -> None:
                self.opened = False

        grabber = _LatestCapture(_FastFakeCap())
        try:
            _time.sleep(0.06)
            ok, latest_frame = grabber.read(timeout=0.5)
            self.assertTrue(ok)
            self.assertIsNotNone(latest_frame)
            self.assertGreater(int(latest_frame[0, 0, 0]), 2)
        finally:
            grabber.release()

        self.service.configure_inputs("live", "0", "1")
        with self.service._lock:
            self.service._stream_viewers = {"inside": 0, "outside": 0}
        vga = np.full((480, 640, 3), 120, dtype=np.uint8)
        for row in range(0, 480, 16):
            cv2.line(vga, (0, row), (639, row), (210, 180, 140), 2)
        ok_jpg, enc_jpg = cv2.imencode(".jpg", vga)
        self.assertTrue(ok_jpg)
        ingest_res = self.service.ingest_client_frame("inside", enc_jpg.tobytes())
        self.assertTrue(ingest_res["success"])
        with self.service._lock:
            self.assertEqual(self.service._inside_frame.shape, (480, 640, 3))
            self.assertEqual(self.service._encoded_frame_ids["inside"], -1)

        gen = self.service.frame_stream("inside")
        try:
            chunk = next(gen)
            self.assertIn(b"\xff\xd8", chunk)
            with self.service._lock:
                self.assertEqual(self.service._encoded_frame_ids["inside"], self.service._frame_ids["inside"])
        finally:
            gen.close()
        with self.service._lock:
            self.assertEqual(self.service._stream_viewers["inside"], 0)

    def test_websocket_ingest_and_monitoring_asgi(self) -> None:
        import app.main as main_mod

        original_service = main_mod.service
        main_mod.service = self.service
        try:
            self.service.configure_inputs("live", "0", "1")

            async def _ws_exchange(path: str, client_ip: str = "127.0.0.1", send_bytes: bytes | None = None):
                scope = {
                    "type": "websocket",
                    "asgi": {"version": "3.0"},
                    "scheme": "ws",
                    "path": path,
                    "raw_path": path.encode("ascii"),
                    "query_string": b"",
                    "headers": [(b"host", b"127.0.0.1:8000")],
                    "client": (client_ip, 52000),
                    "server": ("127.0.0.1", 8000),
                }
                incoming = [{"type": "websocket.connect"}]
                if send_bytes is not None:
                    incoming.append({"type": "websocket.receive", "bytes": send_bytes})
                incoming.append({"type": "websocket.disconnect", "code": 1000})
                idx = 0
                sent_msgs: list[dict] = []

                async def receive():
                    nonlocal idx
                    if idx < len(incoming):
                        msg = incoming[idx]
                        idx += 1
                        return msg
                    await asyncio.sleep(0.05)
                    return {"type": "websocket.disconnect", "code": 1000}

                async def send(msg):
                    sent_msgs.append(msg)

                await main_mod.app(scope, receive, send)
                return sent_msgs

            # 1. Invalid stream & non-local host rejected
            bad_stream = asyncio.run(_ws_exchange("/ws/ingest/invalid"))
            self.assertEqual(bad_stream[0]["type"], "websocket.close")
            self.assertEqual(bad_stream[0]["code"], 1008)

            remote_ws = asyncio.run(_ws_exchange("/ws/ingest/inside", client_ip="8.8.8.8"))
            self.assertEqual(remote_ws[0]["type"], "websocket.close")
            self.assertEqual(remote_ws[0]["code"], 1008)

            # 2. Valid local binary JPEG ingest ack
            vga = np.full((480, 640, 3), 125, dtype=np.uint8)
            for col in range(0, 640, 20):
                cv2.line(vga, (col, 0), (col, 479), (200, 190, 170), 2)
            ok_jpg, enc_jpg = cv2.imencode(".jpg", vga)
            self.assertTrue(ok_jpg)
            prev_stamp = self.service.get_monitoring_stamp()
            ok_ws = asyncio.run(_ws_exchange("/ws/ingest/inside", send_bytes=enc_jpg.tobytes()))
            types = [m["type"] for m in ok_ws]
            self.assertIn("websocket.accept", types)
            text_msgs = [json.loads(m["text"]) for m in ok_ws if m["type"] == "websocket.send" and "text" in m]
            self.assertTrue(text_msgs and text_msgs[0]["success"] is True)
            self.assertNotEqual(self.service.get_monitoring_stamp(), prev_stamp)

            # 3. Monitoring delta WebSocket delivers initial JSON frame cleanly
            async def _ws_mon_once():
                from fastapi import WebSocketDisconnect as _WSDisconnect

                scope = {
                    "type": "websocket",
                    "asgi": {"version": "3.0"},
                    "scheme": "ws",
                    "path": "/ws/monitoring",
                    "raw_path": b"/ws/monitoring",
                    "query_string": b"",
                    "headers": [(b"host", b"127.0.0.1:8000")],
                    "client": ("127.0.0.1", 52001),
                    "server": ("127.0.0.1", 8000),
                }
                step = 0
                got: list[dict] = []

                async def receive():
                    nonlocal step
                    if step == 0:
                        step += 1
                        return {"type": "websocket.connect"}
                    await asyncio.sleep(0.05)
                    return {"type": "websocket.disconnect", "code": 1000}

                async def send(msg):
                    got.append(msg)
                    if msg.get("type") == "websocket.send":
                        raise _WSDisconnect(code=1000)

                await main_mod.app(scope, receive, send)
                return got

            mon_msgs = asyncio.run(_ws_mon_once())
            mon_payloads = [json.loads(m["text"]) for m in mon_msgs if m["type"] == "websocket.send" and "text" in m]
            self.assertTrue(mon_payloads)
            self.assertEqual(mon_payloads[0]["type"], "monitoring_update")
            self.assertIn("risk", mon_payloads[0])
        finally:
            main_mod.service = original_service

    def test_single_stream_risk_score_in_live_and_recorded(self) -> None:
        from app.core.state import InsideState, OutsideState
        from app.fusion.risk_engine import RiskEngine

        engine = RiskEngine(Settings())
        both_off = engine.evaluate(InsideState(), OutsideState())
        self.assertEqual(both_off.level, "Unavailable")
        self.assertEqual(both_off.score, 0)

        in_awake = engine.evaluate(
            InsideState(available=True, face_detected=True, status="Awake"),
            OutsideState(),
        )
        self.assertEqual(in_awake.level, "Partial")
        self.assertEqual(in_awake.score, 0)
        self.assertIn("Partial (Inside only)", in_awake.category)
        self.assertLessEqual(in_awake.confidence, 0.4)

        in_drowsy = RiskEngine(Settings()).evaluate(
            InsideState(available=True, face_detected=True, status="Drowsy"),
            OutsideState(),
        )
        self.assertEqual(in_drowsy.level, "Medium")
        self.assertGreaterEqual(in_drowsy.score, 30)
        self.assertIn("Partial (Inside only)", in_drowsy.category)

        out_engine = RiskEngine(Settings())
        out_busy = out_engine.evaluate(
            InsideState(),
            OutsideState(available=True, vehicle_count=2, close_vehicle=True, close_vehicle_count=2, lane_status="Centered"),
        )
        self.assertEqual(out_busy.level, "Medium")
        self.assertGreaterEqual(out_busy.score, 30)
        self.assertIn("Partial (Outside only)", out_busy.category)

    def test_single_clip_recorded_playback_and_cached_overlay(self) -> None:
        import time as _time

        road_img = np.full((540, 960, 3), 75, dtype=np.uint8)
        road_img[:260, :] = (185, 175, 165)
        cv2.line(road_img, (260, 535), (410, 310), (245, 245, 245), 6)
        cv2.line(road_img, (700, 535), (550, 310), (0, 220, 245), 6)
        self.service._outside_monitor.reset()
        self.service._outside_monitor.analyze(road_img, timestamp=1.0, draw_annotations=False)
        cached_out = self.service._outside_monitor.annotate_cached(road_img)
        self.assertEqual(cached_out.shape, road_img.shape)
        self.assertFalse(np.array_equal(cached_out, road_img))

        in_img = np.full((480, 640, 3), 115, dtype=np.uint8)
        self.service._inside_monitor.reset()
        self.service._inside_monitor.analyze(in_img, timestamp=1.0, draw_annotations=False)
        cached_in = self.service._inside_monitor.annotate_cached(in_img)
        self.assertEqual(cached_in.shape, in_img.shape)
        self.assertFalse(np.array_equal(cached_in, in_img))

        rec_tmp = Path(self._tmpdir) / "single_rec"
        rec_tmp.mkdir(parents=True, exist_ok=True)
        long_out_clip = rec_tmp / "long_out.avi"
        _create_synthetic_video(long_out_clip, frames=80, width=320, height=240, road_lanes=True)
        rec_cfg = Settings(
            snapshot_dir=rec_tmp / "events",
            db_path=rec_tmp / "events.db",
            upload_dir=self.test_settings.upload_dir,
            event_snapshots_enabled=False,
        )
        rec_svc = DualStreamService(rec_cfg)
        rec_svc.register_stream_viewer("outside", 1)
        rec_svc.configure_inputs("recorded", "", str(long_out_clip), restrict_paths=False)
        rec_svc.start()
        try:
            deadline = _time.monotonic() + 20.0
            snap = rec_svc.get_state()
            while _time.monotonic() < deadline:
                snap = rec_svc.get_state()
                if snap["outside"]["available"]:
                    break
                _time.sleep(0.05)
            self.assertTrue(snap["outside"]["available"])
            self.assertNotEqual(snap["fused"]["level"], "Unavailable")
            self.assertIn("Partial (Outside only)", snap["fused"]["category"])
        finally:
            rec_svc.register_stream_viewer("outside", -1)
            rec_svc.stop()

    def test_risk_engine_stationary_queue_and_no_double_counting(self) -> None:
        from app.core.state import InsideState, OutsideState
        from app.fusion.risk_engine import RiskEngine

        engine = RiskEngine(Settings())
        alert_driver = InsideState(
            available=True,
            face_detected=True,
            status="Awake",
            head_pose_direction="Forward",
            ear=0.30,
            baseline_calibrated=True,
        )
        red_queue = OutsideState(
            available=True,
            vehicle_count=2,
            close_vehicle=True,
            close_vehicle_count=1,
            approach_rate=0.0,
            traffic_signal="RED",
            lane_status="Centered",
        )
        res_clean_queue = engine.evaluate(alert_driver, red_queue)
        self.assertEqual(res_clean_queue.level, "Low")
        self.assertLess(res_clean_queue.score, 20)
        self.assertEqual(res_clean_queue.driver_risk, 0)
        self.assertEqual(res_clean_queue.synergy_risk, 0)
        self.assertTrue(any("Waiting behind traffic at red signal" in r for r in res_clean_queue.reasons))

        noisy_queue = OutsideState(
            available=True,
            vehicle_count=2,
            close_vehicle=True,
            close_vehicle_count=1,
            approach_rate=0.0,
            traffic_signal="RED",
            aggressive_driving_detected=True,
            aggressive_driving_score=60,
            lane_status="Centered",
        )
        res_noisy_queue = RiskEngine(Settings()).evaluate(alert_driver, noisy_queue)
        self.assertEqual(res_noisy_queue.level, "Low")
        self.assertLess(res_noisy_queue.score, 30)

        esc_engine = RiskEngine(Settings())
        drowsy_driver = InsideState(
            available=True,
            face_detected=True,
            status="Drowsy",
            head_pose_direction="Forward",
            ear=0.17,
            baseline_calibrated=True,
            ear_normalized=0.68,
            ear_velocity=-0.03,
        )
        closing_red = OutsideState(
            available=True,
            vehicle_count=2,
            close_vehicle=True,
            close_vehicle_count=1,
            rapid_approach=True,
            approach_rate=0.35,
            ttc_warning=True,
            ttc_seconds=1.1,
            traffic_signal="RED",
            lane_status="Centered",
        )
        for _ in range(3):
            esc = esc_engine.evaluate(drowsy_driver, closing_red)
        self.assertEqual(esc.level, "Critical")
        self.assertGreaterEqual(esc.score, 85)
        self.assertGreaterEqual(esc.driver_risk, 40)
        self.assertGreaterEqual(esc.road_risk, 45)
        self.assertGreaterEqual(esc.synergy_risk, 25)
        self.assertTrue(any(r.startswith("[+") and "Driver]" in r for r in esc.reasons))
        self.assertTrue(any(r.startswith("[+") and "Road]" in r for r in esc.reasons))
        self.assertTrue(any(r.startswith("[+") and "Synergy]" in r for r in esc.reasons))

    def test_risk_engine_mirror_check_grace_vs_downward_gaze_and_transient_no_face(self) -> None:
        from app.core.state import InsideState, OutsideState
        from app.fusion.risk_engine import RiskEngine

        clear_road = OutsideState(available=True, lane_status="Centered")
        mirror_turn = InsideState(
            available=True,
            face_detected=True,
            status="Distracted",
            head_pose_direction="Left",
            pitch_deg=0.0,
            attention_score=0.45,
        )
        engine = RiskEngine(Settings())
        t1 = engine.evaluate(mirror_turn, clear_road)
        t2 = engine.evaluate(mirror_turn, clear_road)
        self.assertEqual(t1.driver_risk, 0)
        self.assertEqual(t2.driver_risk, 0)
        self.assertEqual(t2.level, "Low")
        self.assertTrue(any("Brief lateral mirror/blind-spot check" in r for r in t2.reasons))

        t3 = engine.evaluate(mirror_turn, clear_road)
        self.assertGreater(t3.driver_risk, 0)

        down_engine = RiskEngine(Settings())
        lap_gaze = InsideState(
            available=True,
            face_detected=True,
            status="Distracted",
            head_pose_direction="Down",
            pitch_deg=-18.0,
            attention_score=0.30,
        )
        # Brief 1-2 tick downward instrument glance should stay Low; tick 3+ raises raw driver_risk and sustained gaze reaches Medium
        res_down_brief = down_engine.evaluate(lap_gaze, clear_road)
        self.assertEqual(res_down_brief.level, "Low")
        self.assertLess(res_down_brief.driver_risk, 15)
        down_engine.evaluate(lap_gaze, clear_road)
        res_down = down_engine.evaluate(lap_gaze, clear_road)
        self.assertGreaterEqual(res_down.driver_risk, 34)
        self.assertTrue(any("Downward lap/console gaze" in r for r in res_down.reasons))
        for _ in range(3):
            res_down = down_engine.evaluate(lap_gaze, clear_road)
        self.assertEqual(res_down.level, "Medium")

        nf_engine = RiskEngine(Settings())
        no_face = InsideState(available=True, face_detected=False, status="No Face")
        nf1 = nf_engine.evaluate(no_face, clear_road)
        self.assertEqual(nf1.driver_risk, 4)
        self.assertTrue(any("transient occlusion" in r for r in nf1.reasons))
        for _ in range(3):
            nf_sustained = nf_engine.evaluate(no_face, clear_road)
        self.assertEqual(nf_sustained.driver_risk, 12)
        self.assertTrue(any("sustained missing face" in r for r in nf_sustained.reasons))

    def test_risk_engine_asymmetric_smoothing_hysteresis_and_decay_labels(self) -> None:
        from app.core.state import InsideState, OutsideState
        from app.fusion.risk_engine import RiskEngine

        engine = RiskEngine(Settings(high_persistence_frames=2, critical_persistence_frames=2))
        drowsy = InsideState(available=True, face_detected=True, status="Drowsy", ear=0.17, perclos=32.0)
        closing = OutsideState(
            available=True,
            close_vehicle=True,
            rapid_approach=True,
            approach_rate=0.25,
            ttc_warning=True,
            ttc_seconds=1.5,
            lane_status="Centered",
        )
        # First evaluate raw high-risk ticks until High is established cleanly around ~72..82
        medium_or_high = engine.evaluate(drowsy, OutsideState(available=True, close_vehicle=True, lane_status="Centered"))
        high1 = engine.evaluate(drowsy, OutsideState(available=True, close_vehicle=True, lane_status="Centered"))
        self.assertEqual(medium_or_high.driver_risk + medium_or_high.road_risk + medium_or_high.synergy_risk, high1.driver_risk + high1.road_risk + high1.synergy_risk)
        for _ in range(3):
            high_res = engine.evaluate(drowsy, OutsideState(available=True, close_vehicle=True, lane_status="Centered"))
        self.assertEqual(high_res.level, "High")

        clear_in = InsideState(available=True, face_detected=True, status="Awake", ear=0.30, baseline_calibrated=True)
        clear_out = OutsideState(available=True, lane_status="Centered")
        cool_1 = engine.evaluate(clear_in, clear_out)
        # Exit hysteresis keeps High above 52 while score is in [52, 59], labeling Cooling down + [Decay]
        self.assertGreaterEqual(cool_1.score, 52)
        self.assertEqual(cool_1.level, "High")
        self.assertTrue(cool_1.category.startswith("Cooling down ("))
        self.assertTrue(cool_1.reasons[0].startswith("[Decay]"))

        for _ in range(12):
            final = engine.evaluate(clear_in, clear_out)
        self.assertEqual(final.level, "Low")

    def test_risk_engine_confidence_and_xai_snapshot_serialization(self) -> None:
        from app.core.state import InsideState, OutsideState
        from app.fusion.risk_engine import RiskEngine
        import app.main as main_mod

        engine_hi = RiskEngine(Settings())
        res_hi = engine_hi.evaluate(
            InsideState(available=True, face_detected=True, status="Awake", baseline_calibrated=True),
            OutsideState(
                available=True,
                environmental_quality_score=0.95,
                weather_condition="Clear Daylight",
                lane_detected=True,
                lane_status="Centered",
            ),
        )
        engine_lo = RiskEngine(Settings())
        res_lo = engine_lo.evaluate(
            InsideState(available=True, face_detected=True, status="Monitoring", baseline_calibrated=False),
            OutsideState(
                available=True,
                environmental_quality_score=0.20,
                weather_condition="Fog / Low Visibility",
                lane_detected=False,
                lane_status="Unavailable",
            ),
        )
        self.assertGreater(res_hi.confidence, res_lo.confidence)
        self.assertGreaterEqual(res_hi.confidence, 0.80)
        self.assertLessEqual(res_lo.confidence, 0.55)

        fused = RiskEngine(Settings()).evaluate(
            InsideState(available=True, face_detected=True, status="Drowsy", ear=0.18),
            OutsideState(available=True, close_vehicle=True, lane_status="Centered"),
        )
        with self.service._lock:
            self.service.state.fused = fused
        snap = self.service.get_monitoring_snapshot()
        self.assertEqual(snap["risk"]["driver_risk"], fused.driver_risk)
        self.assertEqual(snap["risk"]["road_risk"], fused.road_risk)
        self.assertEqual(snap["risk"]["synergy_risk"], fused.synergy_risk)

        original_service = main_mod.service
        main_mod.service = self.service
        try:
            code, _, body = _asgi_request(main_mod.app, "GET", "/api/state")
            self.assertEqual(code, 200)
            payload = json.loads(body.decode("utf-8"))
            self.assertEqual(payload["fused"]["driver_risk"], fused.driver_risk)
            self.assertEqual(payload["fused"]["road_risk"], fused.road_risk)
            self.assertEqual(payload["fused"]["synergy_risk"], fused.synergy_risk)
        finally:
            main_mod.service = original_service

    def test_audit_cv_bugfixes(self) -> None:
        from app.core.feed_health import assess_frame
        from app.models.inside_monitor import CUP_CLASS_ID

        self.assertEqual(CUP_CLASS_ID, 41)

        lens_cap = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(assess_frame(lens_cap).status, "degraded")

        night_scene = np.zeros((240, 320, 3), dtype=np.uint8)
        for y in (60, 100, 140, 180):
            cv2.line(night_scene, (20, y), (300, y), (255, 255, 255), 2)
        cv2.rectangle(night_scene, (120, 80), (150, 110), (255, 255, 255), 2)
        cv2.rectangle(night_scene, (170, 80), (200, 110), (255, 255, 255), 2)
        night_health = assess_frame(night_scene)
        self.assertEqual(night_health.status, "ok")

        inside_mon = self.service._inside_monitor
        inside_mon.reset()
        inside_mon._pitch_offset = 12.5
        inside_mon._yaw_offset = -7.5
        inside_mon._perclos_history.extend([1.0, 1.0, 1.0])
        inside_mon.reset()
        self.assertEqual(inside_mon._pitch_offset, 0.0)
        self.assertEqual(inside_mon._yaw_offset, 0.0)
        self.assertEqual(len(inside_mon._perclos_history), 0)

        black_gray = np.zeros((240, 320), dtype=np.uint8)
        left_pts = [(80, 100), (90, 96), (105, 96), (115, 100), (105, 104), (90, 104)]
        right_pts = [(180, 100), (190, 96), (205, 96), (215, 100), (205, 104), (190, 104)]
        self.assertTrue(inside_mon._eyes_visibly_occluded(black_gray, left_pts, right_pts))

        dark_bgr = np.full((360, 480, 3), 18, dtype=np.uint8)
        sb_det, sb_status, _, _ = inside_mon._detect_seatbelt(dark_bgr, (180, 60, 280, 160), chin_y=165)
        self.assertFalse(sb_det)
        self.assertEqual(sb_status, "Unknown")

        out_mon = self.service._outside_monitor
        out_mon.reset()
        cap = cv2.VideoCapture(str(self.outside_clip))
        try:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                res = out_mon.analyze(frame, timestamp=idx / 10.0, draw_annotations=False)
                self.assertFalse(res.state.weaving_detected)
                self.assertNotEqual(res.state.lane_status, "Repeated Weaving")
                idx += 1
            self.assertGreater(idx, 10)
        finally:
            cap.release()

    def test_audit_service_bugfixes(self) -> None:
        hash_index = self.test_settings.upload_dir / ".upload_hashes.json"
        created_mp4s: list[Path] = []
        hash_index.write_text('{"sample": "value"}', encoding="utf-8")
        try:
            count = self.test_settings.upload_retention_max_files + 3
            for idx in range(count):
                p = self.test_settings.upload_dir / f"prune_dummy_{idx}.mp4"
                p.write_bytes(b"0" * 128)
                created_mp4s.append(p)
            self.service._prune_upload_dir()
            self.assertTrue(hash_index.is_file())
            remaining_mp4s = [p for p in created_mp4s if p.exists()]
            self.assertLessEqual(len(remaining_mp4s), self.test_settings.upload_retention_max_files)
        finally:
            hash_index.unlink(missing_ok=True)
            for p in created_mp4s:
                p.unlink(missing_ok=True)

        class _ClosedCap:
            def isOpened(self) -> bool:
                return False

            def release(self) -> None:
                pass

        orig_vc = cv2.VideoCapture
        with self.service._lock:
            prev_mode = self.service.state.input.mode
            prev_enabled = self.service.state.input.enabled
            prev_in_src = self.service.state.input.inside_source
            prev_out_src = self.service.state.input.outside_source
            prev_out_avail = self.service.state.outside.available
            prev_ended = dict(self.service._ended_streams)

        try:
            with self.service._lock:
                self.service.state.input.mode = "live"
                self.service.state.input.enabled = True
                self.service.state.input.inside_source = "0"
                self.service.state.input.outside_source = "1"
                self.service.state.inside.available = False
                self.service.state.outside.available = False
            cv2.VideoCapture = lambda *args, **kwargs: _ClosedCap()
            cams = self.service.list_cameras()
            self.assertEqual(cams, [])
        finally:
            cv2.VideoCapture = orig_vc
            with self.service._lock:
                self.service.state.input.mode = prev_mode
                self.service.state.input.enabled = prev_enabled
                self.service.state.input.inside_source = prev_in_src
                self.service.state.input.outside_source = prev_out_src
                self.service.state.outside.available = prev_out_avail
                self.service._ended_streams = prev_ended

        try:
            with self.service._lock:
                self.service.state.input.mode = "recorded"
                self.service.state.input.enabled = False
                self.service.state.input.inside_source = str(self.inside_clip)
                self.service.state.input.outside_source = str(self.outside_clip)
                self.service._ended_streams = {"inside": True, "outside": True}
                prev_seek = self.service._seek_versions["inside"]
            res = self.service.resume_processing()
            self.assertTrue(res["enabled"])
            self.assertEqual(self.service._ended_streams, {"inside": False, "outside": False})
            self.assertGreater(self.service._seek_versions["inside"], prev_seek)

            # Natural non-loop EOF keeps enabled=True yet marks playback.ended=True and allows resume_processing() rewind
            with self.service._lock:
                self.service.state.input.enabled = True
                self.service._playback_loop = False
                self.service._ended_streams = {"inside": True, "outside": True}
                prev_seek2 = self.service._seek_versions["inside"]
                self.service._update_fused_state_locked()
                self.assertTrue(self.service.state.playback.ended)
            res2 = self.service.resume_processing()
            self.assertTrue(res2["enabled"])
            self.assertFalse(self.service.get_state()["playback"]["ended"])
            self.assertEqual(self.service._ended_streams, {"inside": False, "outside": False})
            self.assertGreater(self.service._seek_versions["inside"], prev_seek2)

            # Warmup helper runs idempotently without disturbing analysis
            self.service._warm_stream_model_once("inside", 640, 480)
            self.assertTrue(self.service._inside_warmed)
            lib = self.service.list_media_library()
            sample_names = {item["name"] for item in lib.get("samples", [])}
            self.assertTrue({"demo_inside.mp4", "demo_outside.mp4"}.issubset(sample_names))
        finally:
            with self.service._lock:
                self.service.state.input.mode = prev_mode
                self.service.state.input.enabled = prev_enabled
                self.service.state.input.inside_source = prev_in_src
                self.service.state.input.outside_source = prev_out_src
                self.service._ended_streams = prev_ended
                self.service._update_fused_state_locked()


if __name__ == "__main__":
    unittest.main()
