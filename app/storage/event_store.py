from __future__ import annotations

from contextlib import closing
import csv
from dataclasses import replace
from datetime import datetime
import hashlib
import io
import json
import logging
from pathlib import Path
import queue
import sqlite3
import threading
import time
import uuid
from urllib.parse import quote

import cv2

from app.config import Settings
from app.core.state import FusedState, InsideState, OutsideState


logger = logging.getLogger(__name__)


class EventStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._last_logged_at = 0.0
        self._last_signature = ""
        self._last_logged_level = ""
        self._write_queue: queue.Queue = queue.Queue(maxsize=32)
        self._stop_writer = threading.Event()
        self._writer_thread: threading.Thread | None = None
        self._writer_lock = threading.Lock()
        self._status_lock = threading.Lock()
        self._accepting = True
        self._failed_events = 0
        self._dropped_events = 0
        self._last_error = ""
        self._version = 0
        self.settings.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.settings.db_path, timeout=10.0)
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    @property
    def version(self) -> int:
        with self._status_lock:
            return self._version

    def _ensure_writer_started(self) -> None:
        if self._writer_thread is not None and self._writer_thread.is_alive():
            return
        self._stop_writer.clear()
        self._writer_thread = threading.Thread(target=self._writer_loop, name="event-store-writer", daemon=True)
        self._writer_thread.start()

    def _record_failure(self, message: str, *, dropped: bool = False) -> None:
        logger.error("Incident persistence: %s", message)
        with self._status_lock:
            self._last_error = message
            if dropped:
                self._dropped_events += 1
            else:
                self._failed_events += 1

    def status(self) -> dict:
        with self._status_lock:
            return {"ok": not self._last_error, "last_error": self._last_error,
                    "failed_events": self._failed_events, "dropped_events": self._dropped_events,
                    "pending": self._write_queue.unfinished_tasks}

    def start_accepting(self) -> None:
        with self._writer_lock:
            if self._writer_thread is not None and self._writer_thread.is_alive() and self._stop_writer.is_set():
                raise RuntimeError("Previous incident writer has not stopped")
            self._accepting = True
            self._stop_writer.clear()

    def _writer_loop(self) -> None:
        while not self._stop_writer.is_set() or not self._write_queue.empty():
            try:
                item = self._write_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                for attempt in range(3):
                    try:
                        self._persist_event(*item)
                        break
                    except Exception as exc:
                        if attempt == 2:
                            self._record_failure(f"Event failed after 3 attempts: {type(exc).__name__}: {exc}")
                        else:
                            logger.warning("Incident write retry %s: %s", attempt + 1, exc)
                            time.sleep(0.1 * (attempt + 1))
            finally:
                self._write_queue.task_done()

    def flush_and_stop(self, timeout: float = 15.0) -> bool:
        with self._writer_lock:
            self._accepting = False
            self._stop_writer.set()
            thread = self._writer_thread
        if thread is None:
            return True
        thread.join(timeout=timeout)
        if thread.is_alive():
            self._record_failure(f"Shutdown timed out; {self._write_queue.unfinished_tasks} incident(s) pending")
            return False
        with self._writer_lock:
            self._writer_thread = None
        return True

    def _should_log(
        self,
        fused: FusedState,
        inside_state: InsideState,
        outside_state: OutsideState,
    ) -> bool:
        signature = self._build_signature(fused, inside_state, outside_state)
        now = time.time()
        same_sig_cooldown = float(self.settings.high_event_cooldown_sec)
        global_cooldown = max(3.0, same_sig_cooldown * 0.25)

        with self._lock:
            elapsed = now - self._last_logged_at
            is_escalation = fused.level == "Critical" and self._last_logged_level != "Critical"
            if signature == self._last_signature and elapsed < same_sig_cooldown:
                return False
            if not is_escalation and elapsed < global_cooldown:
                return False
            self._last_signature = signature
            self._last_logged_at = now
            self._last_logged_level = fused.level
            return True

    def _persist_event(
        self,
        fused: FusedState,
        inside_state: InsideState,
        outside_state: OutsideState,
        inside_frame,
        outside_frame,
        replay: list[dict] | None = None,
    ) -> None:
        # Insert and snapshot attachment are one transaction. A failed attempt rolls
        # back before retry, preventing duplicate incident rows.
        paths = []
        try:
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                cursor = conn.execute(
                    "INSERT INTO events (created_at, risk_level, risk_score, category, confidence, inside_status, outside_traffic, reasons_json, replay_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (datetime.now().isoformat(timespec="seconds"), fused.level, fused.score, fused.category,
                     fused.confidence, inside_state.status, outside_state.traffic_level, json.dumps(fused.reasons), json.dumps(replay or [])),
                )
                event_id = int(cursor.lastrowid)
                names = {}
                for stream_name, frame in (("inside", inside_frame), ("outside", outside_frame)):
                    if frame is not None:
                        name = f"event_{event_id}_{stream_name}_{uuid.uuid4().hex}.jpg"
                        paths.append(self.settings.snapshot_dir / name)
                        names[stream_name] = self._save_snapshot(event_id, stream_name, frame, name)
                inside_name = names.get("inside")
                outside_name = names.get("outside")
                conn.execute("UPDATE events SET inside_snapshot = ?, outside_snapshot = ? WHERE id = ?", (inside_name, outside_name, event_id))
                conn.commit()
            with self._status_lock:
                self._version += 1
        except Exception:
            for path in paths:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not remove failed incident snapshot")
            raise

    def enqueue_event(
        self,
        fused: FusedState,
        inside_state: InsideState,
        outside_state: OutsideState,
        inside_frame,
        outside_frame,
        replay: list[dict] | None = None,
    ) -> None:
        """Non-blocking background persistence path safe to call from hot capture/fusion paths."""
        if not self._should_log(fused, inside_state, outside_state):
            return None
        in_copy = inside_frame.copy() if self.settings.event_snapshots_enabled and inside_frame is not None else None
        out_copy = outside_frame.copy() if self.settings.event_snapshots_enabled and outside_frame is not None else None
        replay_copy = json.loads(json.dumps(replay or []))
        with self._writer_lock:
            if not self._accepting:
                self._record_failure("Event rejected during shutdown", dropped=True)
                return None
            try:
                self._write_queue.put_nowait(
                    (replace(fused, reasons=list(fused.reasons)), replace(inside_state), replace(outside_state), in_copy, out_copy, replay_copy)
                )
                self._ensure_writer_started()
            except queue.Full:
                self._record_failure("Incident queue full; event dropped", dropped=True)
                with self._lock:
                    self._last_logged_at = 0.0
        return None

    def maybe_log_event(
        self,
        fused: FusedState,
        inside_state: InsideState,
        outside_state: OutsideState,
        inside_frame,
        outside_frame,
    ) -> None:
        if not self._should_log(fused, inside_state, outside_state):
            return None
        self._persist_event(fused, inside_state, outside_state,
                            inside_frame if self.settings.event_snapshots_enabled else None,
                            outside_frame if self.settings.event_snapshots_enabled else None)
        return None

    def fetch_recent(self, limit: int = 10) -> list[dict]:
        return self.fetch_events(limit=limit)

    def fetch_events(
        self,
        limit: int = 24,
        risk_level: str | None = None,
        category: str | None = None,
        search: str | None = None,
    ) -> list[dict]:
        normalized_limit = max(int(limit), 1)
        clauses: list[str] = []
        params: list[object] = []

        if risk_level:
            clauses.append("UPPER(risk_level) = UPPER(?)")
            params.append(risk_level)

        if category:
            clauses.append("UPPER(category) LIKE UPPER(?)")
            params.append(f"%{category}%")

        if search:
            clauses.append(
                "(created_at LIKE ? OR category LIKE ? OR inside_status LIKE ? OR outside_traffic LIKE ? OR reasons_json LIKE ?)"
            )
            term = f"%{search}%"
            params.extend([term, term, term, term, term])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT
                id,
                created_at,
                risk_level,
                risk_score,
                category,
                confidence,
                inside_status,
                outside_traffic,
                reasons_json,
                replay_json,
                inside_snapshot,
                outside_snapshot,
                acknowledged
            FROM events
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(normalized_limit)

        with closing(self._connect()) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()

        return [self._row_to_event(row) for row in rows]

    def _ensure_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    risk_level TEXT NOT NULL,
                    risk_score INTEGER NOT NULL,
                    category TEXT NOT NULL DEFAULT 'Normal Driving',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    inside_status TEXT NOT NULL,
                    outside_traffic TEXT NOT NULL,
                    reasons_json TEXT NOT NULL,
                    replay_json TEXT NOT NULL DEFAULT '[]',
                    inside_snapshot TEXT,
                    outside_snapshot TEXT,
                    acknowledged INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            # Automatic schema migration
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(events)").fetchall()}
            if "category" not in existing_cols:
                conn.execute("ALTER TABLE events ADD COLUMN category TEXT NOT NULL DEFAULT 'Normal Driving'")
            if "confidence" not in existing_cols:
                conn.execute("ALTER TABLE events ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0")
            if "acknowledged" not in existing_cols:
                conn.execute("ALTER TABLE events ADD COLUMN acknowledged INTEGER NOT NULL DEFAULT 0")
            if "replay_json" not in existing_cols:
                conn.execute("ALTER TABLE events ADD COLUMN replay_json TEXT NOT NULL DEFAULT '[]'")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_risk_level ON events(risk_level)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_acknowledged ON events(acknowledged)")
            conn.commit()

    def _insert_event(
        self,
        fused: FusedState,
        inside_state: InsideState,
        outside_state: OutsideState,
    ) -> int:
        created_at = datetime.now().isoformat(timespec="seconds")
        reasons_json = json.dumps(fused.reasons)
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                """
                INSERT INTO events (
                    created_at,
                    risk_level,
                    risk_score,
                    category,
                    confidence,
                    inside_status,
                    outside_traffic,
                    reasons_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    fused.level,
                    fused.score,
                    fused.category,
                    fused.confidence,
                    inside_state.status,
                    outside_state.traffic_level,
                    reasons_json,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def _attach_snapshots(
        self,
        event_id: int,
        inside_snapshot: str | None,
        outside_snapshot: str | None,
    ) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE events
                SET inside_snapshot = ?, outside_snapshot = ?
                WHERE id = ?
                """,
                (inside_snapshot, outside_snapshot, event_id),
            )
            conn.commit()

    def _save_snapshot(self, event_id: int, stream_name: str, frame, snapshot_name: str | None = None) -> str | None:
        if frame is None:
            return None

        snapshot_name = snapshot_name or f"event_{event_id}_{stream_name}_{uuid.uuid4().hex}.jpg"
        snapshot_path = self.settings.snapshot_dir / snapshot_name
        target_frame = frame
        if hasattr(frame, "shape") and len(frame.shape) >= 2:
            height, width = int(frame.shape[0]), int(frame.shape[1])
            if width > 640:
                scaled_height = max(1, int(round(height * (640.0 / float(width)))))
                target_frame = cv2.resize(frame, (640, scaled_height), interpolation=cv2.INTER_AREA)
        quality = max(40, min(95, int(getattr(self.settings, "snapshot_jpeg_quality", 72))))
        success = cv2.imwrite(
            str(snapshot_path),
            target_frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if not success:
            raise OSError(f"Could not write incident snapshot: {snapshot_path}")
        self._prune_snapshot_dir(protected_name=snapshot_name)
        return snapshot_name

    def _prune_snapshot_dir(self, protected_name: str | None = None) -> None:
        max_files = max(10, int(getattr(self.settings, "snapshot_retention_max_files", 150)))
        try:
            candidates = list(self.settings.snapshot_dir.glob("event_*.jpg"))
        except OSError:
            return
        if len(candidates) <= max_files:
            return
        candidates.sort(key=lambda item: item.stat().st_mtime if item.exists() else 0.0, reverse=True)
        for stale in candidates[max_files:]:
            if protected_name and stale.name == protected_name:
                continue
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                continue

    @staticmethod
    def _build_signature(
        fused: FusedState,
        inside_state: InsideState,
        outside_state: OutsideState,
    ) -> str:
        raw = "|".join(
            [
                fused.level,
                inside_state.status,
                str(inside_state.phone_detected),
                outside_state.traffic_level,
                str(outside_state.close_vehicle),
                str(min(outside_state.close_vehicle_count, 2)),
            ]
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _row_to_event(self, row: sqlite3.Row) -> dict:
        reasons = []
        try:
            reasons = json.loads(row["reasons_json"]) if row["reasons_json"] else []
        except json.JSONDecodeError:
            reasons = []

        try:
            replay = json.loads(row["replay_json"]) if row["replay_json"] else []
        except (json.JSONDecodeError, TypeError):
            replay = []
        if not isinstance(replay, list):
            replay = []

        inside_snapshot = row["inside_snapshot"] or ""
        outside_snapshot = row["outside_snapshot"] or ""

        row_keys = row.keys() if hasattr(row, "keys") else []
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "risk_level": row["risk_level"],
            "risk_score": row["risk_score"],
            "category": row["category"] if "category" in row_keys else "Normal Driving",
            "confidence": float(row["confidence"]) if "confidence" in row_keys else 1.0,
            "inside_status": row["inside_status"],
            "outside_traffic": row["outside_traffic"],
            "reasons": reasons,
            "replay": replay,
            "acknowledged": bool(row["acknowledged"]) if "acknowledged" in row_keys else False,
            "inside_snapshot_url": self._snapshot_url(inside_snapshot),
            "outside_snapshot_url": self._snapshot_url(outside_snapshot),
        }

    def acknowledge_event(self, event_id: int) -> bool:
        with closing(self._connect()) as conn:
            cursor = conn.execute("UPDATE events SET acknowledged = 1 WHERE id = ?", (int(event_id),))
            conn.commit()
            updated = cursor.rowcount > 0
        if updated:
            with self._status_lock:
                self._version += 1
        return updated

    def get_analytics_summary(self) -> dict:
        with closing(self._connect()) as conn:
            conn.row_factory = sqlite3.Row
            total_events = conn.execute("SELECT COUNT(*) AS c FROM events").fetchone()["c"]

            level_rows = conn.execute(
                "SELECT risk_level, COUNT(*) AS count FROM events GROUP BY risk_level"
            ).fetchall()
            risk_levels = {row["risk_level"]: row["count"] for row in level_rows}

            cat_rows = conn.execute(
                "SELECT category, COUNT(*) AS count FROM events GROUP BY category ORDER BY count DESC LIMIT 8"
            ).fetchall()
            categories = [{"category": row["category"], "count": row["count"]} for row in cat_rows]

            drv_rows = conn.execute(
                "SELECT inside_status, COUNT(*) AS count FROM events GROUP BY inside_status ORDER BY count DESC LIMIT 6"
            ).fetchall()
            driver_states = [{"status": row["inside_status"], "count": row["count"]} for row in drv_rows]

            trf_rows = conn.execute(
                "SELECT outside_traffic, COUNT(*) AS count FROM events GROUP BY outside_traffic ORDER BY count DESC"
            ).fetchall()
            traffic_levels = [{"traffic": row["outside_traffic"], "count": row["count"]} for row in trf_rows]

            trend_rows = conn.execute(
                "SELECT id, created_at, risk_score, risk_level, category FROM events ORDER BY id DESC LIMIT 30"
            ).fetchall()
            trend = [
                {
                    "id": row["id"],
                    "time": row["created_at"].split("T")[-1] if "T" in row["created_at"] else row["created_at"],
                    "score": row["risk_score"],
                    "level": row["risk_level"],
                    "category": row["category"],
                }
                for row in reversed(trend_rows)
            ]

            ack_row = conn.execute("SELECT COUNT(*) AS c FROM events WHERE acknowledged = 1").fetchone()
            ack_count = ack_row["c"] if ack_row else 0

            avg_row = conn.execute("SELECT AVG(risk_score) AS a FROM events").fetchone()
            avg_score = round(float(avg_row["a"]), 1) if avg_row and avg_row["a"] is not None else 0.0

            return {
                "total_events": total_events,
                "critical_count": risk_levels.get("Critical", 0),
                "high_count": risk_levels.get("High", 0),
                "medium_count": risk_levels.get("Medium", 0),
                "low_count": risk_levels.get("Low", 0),
                "acknowledged_count": ack_count,
                "unacknowledged_count": max(0, total_events - ack_count),
                "average_risk_score": avg_score,
                "risk_levels": risk_levels,
                "categories": categories,
                "driver_states": driver_states,
                "traffic_levels": traffic_levels,
                "score_trend": trend,
            }

    def export_csv(
        self,
        risk_level: str | None = None,
        category: str | None = None,
        search: str | None = None,
    ) -> str:
        events = self.fetch_events(limit=5000, risk_level=risk_level, category=category, search=search)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "Event ID",
            "Timestamp",
            "Risk Level",
            "Risk Score",
            "Category",
            "Confidence",
            "Inside Status",
            "Outside Traffic",
            "Acknowledged",
            "Reasons",
        ])
        for event in events:
            writer.writerow([
                event["id"],
                event["created_at"],
                event["risk_level"],
                event["risk_score"],
                event.get("category", "Normal Driving"),
                event.get("confidence", 1.0),
                event["inside_status"],
                event["outside_traffic"],
                "Yes" if event.get("acknowledged") else "No",
                " | ".join(event.get("reasons", [])),
            ])
        return output.getvalue()

    @staticmethod
    def _placeholder_snapshot() -> str:
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 640 360'>"
            "<rect width='640' height='360' fill='#dce5f2'/>"
            "<text x='50%' y='50%' dominant-baseline='middle' text-anchor='middle' "
            "fill='#6e7f95' font-family='Segoe UI, Arial' font-size='24'>No snapshot</text>"
            "</svg>"
        )
        return f"data:image/svg+xml;utf8,{quote(svg)}"

    def _snapshot_url(self, snapshot_name: str) -> str:
        if not snapshot_name:
            return self._placeholder_snapshot()
        snapshot_path = self.settings.snapshot_dir / snapshot_name
        if not snapshot_path.exists():
            return self._placeholder_snapshot()
        return f"/events-media/{Path(snapshot_name).name}"
