"""Offline dual-video benchmark. Does not open the incident DB or store video.

See README for manifest schema and interpretation. Annotations must cover every
alert-worthy event in a clip before its false-alert rate can be interpreted.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
from app.config import Settings
from app.core.feed_health import assess_frame
from app.core.state import InsideState, OutsideState
from app.fusion.risk_engine import RiskEngine
from app.models.inside_monitor import InsideMonitor
from app.models.outside_monitor import OutsideMonitor


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile95(values):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[math.ceil(len(ordered) * 0.95) - 1], 3)


def match_alerts(windows, onsets, duration, exhaustive):
    """One-to-one first-onset matching. An onset before a window is not a hit."""
    matched = set()
    latencies = []
    false_count = 0
    duplicate_count = 0
    for onset in onsets:
        candidates = [i for i, (start, end) in enumerate(windows) if start <= onset < end]
        if candidates:
            i = candidates[0]
            if i in matched:
                duplicate_count += 1
            else:
                matched.add(i)
                latencies.append(round(onset - windows[i][0], 3))
        else:
            false_count += 1
    hits = len(matched)
    return {"events": len(windows), "hits": hits, "misses": len(windows) - hits,
            "recall": round(hits / len(windows), 4) if windows else None,
            "false_alerts": false_count if exhaustive else None, "duplicate_alerts": duplicate_count,
            "false_alerts_per_hour": round(false_count / (duration / 3600), 3) if exhaustive and duration else None,
            "alert_latency_sec": latencies, "median_alert_latency_sec": round(statistics.median(latencies), 3) if latencies else None,
            "p95_alert_latency_sec": percentile95(latencies),
            "false_alert_note": "Requires exhaustive labels; outside-window onsets per total clip hour, including degraded time" if exhaustive else "Unavailable: labels are not declared exhaustive"}


def load_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("label_source") not in {"synthetic", "independent"}:
        raise ValueError("label_source must be synthetic or independent")
    clips = manifest.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError("clips must be a non-empty list")
    for clip in clips:
        if not isinstance(clip, dict):
            raise ValueError("each clip must be an object")
        if not isinstance(clip.get("condition"), str) or not clip["condition"].strip():
            raise ValueError("each clip needs a nonempty condition")
        if not isinstance(clip.get("exhaustive"), bool) or not isinstance(clip.get("events"), list):
            raise ValueError("each clip needs boolean exhaustive and an events list")
        for key in ("inside_video", "outside_video"):
            if not isinstance(clip.get(key), str) or not clip[key]:
                raise ValueError(f"each clip needs {key}")
    return manifest


def inspect_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps, frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not 1 < fps <= 120 or frames <= 0:
        cap.release()
        raise ValueError(f"Video needs valid fps and frame count: {path}")
    return cap, fps, frames


def read_at(cap, fps, t, width, height):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    if not ok or frame is None:
        raise ValueError(f"Video frame could not be decoded at {t:.3f}s")
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def run_clip(clip, root, settings, inside_monitor, outside_monitor, sample_hz):
    paths = [(root / Path(clip[k])).resolve() for k in ("inside_video", "outside_video")]
    captures = []
    try:
        for p in paths:
            captures.append(inspect_video(p))
        (ic, ifps, inf), (oc, ofps, outf) = captures
        duration = min(inf / ifps, outf / ofps)
        windows = []
        for event in clip["events"]:
            start, end = float(event["start_sec"]), float(event["end_sec"])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration):
                raise ValueError("event intervals must be finite and inside the shared clip duration")
            windows.append((start, end))
        windows.sort()
        if any(a[1] > b[0] for a, b in zip(windows, windows[1:])):
            raise ValueError("event intervals must not overlap")
        inside_monitor.reset(); outside_monitor.reset(); engine = RiskEngine(settings)
        bad = {"inside": False, "outside": False}
        health_counts = {"inside": 0, "outside": 0}
        onsets, processing_times = [], []
        prior_alert = False
        count = int(math.ceil(duration * sample_hz))
        for i in range(count):
            t = i / sample_hz
            if t >= duration:
                break
            started = time.perf_counter()
            frames = (read_at(ic, ifps, t, settings.inside_width, settings.inside_height),
                      read_at(oc, ofps, t, settings.outside_width, settings.outside_height))
            states = []
            for name, frame, monitor in zip(("inside", "outside"), frames, (inside_monitor, outside_monitor)):
                health = assess_frame(frame)
                if health.status != "ok":
                    health_counts[name] += 1
                    if not bad[name]: monitor.reset()
                    bad[name] = True
                    states.append(InsideState(available=False, status="Unavailable", confidence_note=health.reason) if name == "inside" else OutsideState(available=False, traffic_level="Unavailable", confidence_note=health.reason))
                else:
                    bad[name] = False
                    states.append(monitor.analyze(frame, timestamp=t).state)
            fused = engine.evaluate(*states)
            is_alert = fused.level in {"High", "Critical"}
            if is_alert and not prior_alert:
                onsets.append(round(t, 3))
            prior_alert = is_alert
            processing_times.append(time.perf_counter() - started)
        result = match_alerts(windows, onsets, duration, clip["exhaustive"])
        result.update({"condition": clip["condition"], "duration_sec": round(duration, 3), "sample_count": len(processing_times),
                       "inside_degraded_samples": health_counts["inside"], "outside_degraded_samples": health_counts["outside"],
                       "p95_processing_seconds_per_sample": percentile95(processing_times),
                       "inside_sha256": sha256(paths[0]), "outside_sha256": sha256(paths[1])})
        return result
    finally:
        for cap, _, _ in captures:
            cap.release()


def run_manifest(path, sample_hz=2.0):
    if not 0 < sample_hz <= 25:
        raise ValueError("sample-hz must be > 0 and <= 25")
    path = Path(path).resolve()
    manifest = load_manifest(path)
    settings = Settings()
    inside, outside = InsideMonitor(settings), OutsideMonitor(settings)
    results = [run_clip(c, path.parent, settings, inside, outside, sample_hz) for c in manifest["clips"]]
    conditions = {}
    for r in results:
        c = conditions.setdefault(r["condition"], {"clips": 0, "events": 0, "hits": 0, "misses": 0, "duration_sec": 0.0, "false_alerts": 0, "exhaustive": True, "alert_latency_sec": []})
        c["clips"] += 1; c["events"] += r["events"]; c["hits"] += r["hits"]; c["misses"] += r["misses"]
        c["duration_sec"] += r["duration_sec"]
        c["alert_latency_sec"].extend(r["alert_latency_sec"])
        if r["false_alerts"] is None: c["exhaustive"] = False
        else: c["false_alerts"] += r["false_alerts"]
    for c in conditions.values():
        c["duration_sec"] = round(c["duration_sec"], 3)
        c["recall"] = round(c["hits"] / c["events"], 4) if c["events"] else None
        c["p95_alert_latency_sec"] = percentile95(c["alert_latency_sec"])
        c["median_alert_latency_sec"] = round(statistics.median(c["alert_latency_sec"]), 3) if c["alert_latency_sec"] else None
        c["false_alerts_per_hour"] = round(c["false_alerts"] / (c["duration_sec"] / 3600), 3) if c["exhaustive"] and c["duration_sec"] else None
        if not c["exhaustive"]: c["false_alerts"] = None
    config_keys = ("yolo_model", "inside_phone_model", "yolo_confidence", "yolo_iou", "yolo_imgsz", "yolo_device", "inside_width", "inside_height", "outside_width", "outside_height", "risk_smoothing_window", "high_persistence_frames", "critical_persistence_frames", "phone_consec_frames")
    config = {key: getattr(settings, key) for key in config_keys}
    model_hashes = {str(config[key]): sha256(Path(config[key])) for key in ("yolo_model", "inside_phone_model") if Path(config[key]).is_file()}
    source_root = ROOT_DIR
    code_paths = ("scripts/benchmark_replay.py", "app/core/feed_health.py", "app/models/inside_monitor.py", "app/models/outside_monitor.py", "app/fusion/risk_engine.py")
    code_hashes = {p: sha256(source_root / p) for p in code_paths}
    return {"label_source": manifest["label_source"], "manifest_sha256": sha256(path), "sample_hz": sample_hz,
            "config": config, "model_sha256": model_hashes, "code_sha256": code_hashes, "opencv_version": cv2.__version__,
            "warning": "Synthetic labels do not establish accuracy. Independent labels must be reviewed, complete and separated by person/trip. Relative video alignment is assumed, not verified. Alert latency is video time; processing time is wall time. No driving-safety claim.",
            "conditions": conditions, "clips": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON manifest with independent or explicitly synthetic labels")
    parser.add_argument("--sample-hz", type=float, default=2.0)
    parser.add_argument("--output", help="Optional NEW JSON output file; existing files are never overwritten")
    args = parser.parse_args()
    try:
        result = run_manifest(args.manifest, args.sample_hz)
        content = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            with Path(args.output).open("x", encoding="utf-8") as f: f.write(content)
        print(content)
    except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
        print(f"Benchmark error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
