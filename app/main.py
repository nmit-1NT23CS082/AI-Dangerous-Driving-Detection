from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import ipaddress
import logging
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.services.system_service import DualStreamService


logger = logging.getLogger(__name__)
service = DualStreamService(settings)
static_dir = Path(__file__).parent / "static"
_stream_slot_lock = threading.Lock()
_active_streams = 0
_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' ws: wss:; "
    "frame-ancestors 'none'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)


class InputConfigPayload(BaseModel):
    mode: str
    inside_source: str | None = None
    outside_source: str | None = None


class ControlPayload(BaseModel):
    action: str


class PlaybackPayload(BaseModel):
    speed: float | None = None
    seek_sec: float | None = None
    loop: bool | None = None
    replay: bool = False


class FastScanPayload(BaseModel):
    inside_source: str | None = ""
    outside_source: str | None = ""
    sample_hz: float = 2.0


class RuntimeSettingsPayload(BaseModel):
    outside_profile: str | None = None
    yolo_confidence: float | None = None
    ear_threshold: float | None = None
    event_snapshots_enabled: bool | None = None


class PreflightPayload(BaseModel):
    stream_name: str
    sha256: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    service.start()
    try:
        yield
    except asyncio.CancelledError:
        # Uvicorn on Windows can cancel the lifespan task during Ctrl+C or reload.
        # Treat that as a normal shutdown so the app exits without a noisy traceback.
        pass
    finally:
        service.stop()


app = FastAPI(
    title="Dual-Stream Intelligent Driving Safety System",
    version="2.0.0",
    lifespan=lifespan,
)

def _local_request_allowed(client, headers, method: str = "GET") -> bool:
    """Local demo only: reject proxies, remote peers, hostile Hosts and cross-origin browsers."""
    try:
        if not client or not ipaddress.ip_address(client.host).is_loopback:
            return False
        if any(headers.get(key) for key in ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-real-ip", "cf-connecting-ip")):
            return False
        host = headers.get("host", "")
        hostname = urlsplit("//" + host).hostname
        if hostname not in {"localhost", "127.0.0.1", "::1"}:
            return False
        origin = headers.get("origin")
        if origin:
            parsed = urlsplit(origin)
            if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() != host.lower():
                return False
        sec_fetch = headers.get("sec-fetch-site", "").lower()
        if sec_fetch == "cross-site":
            return False
        if method.upper() in {"POST", "PUT", "PATCH", "DELETE"}:
            if sec_fetch and sec_fetch not in {"same-origin", "none"}:
                return False
            if not origin:
                referer = headers.get("referer")
                if referer:
                    parsed_ref = urlsplit(referer)
                    if parsed_ref.scheme not in {"http", "https"} or parsed_ref.netloc.lower() != host.lower():
                        return False
            content_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if content_type in {"application/x-www-form-urlencoded", "multipart/form-data", "text/plain"}:
                return False
        return True
    except ValueError:
        return False


def _apply_security_headers(response: Response, path: str) -> Response:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
    response.headers.setdefault("Content-Security-Policy", _CSP_POLICY)
    if path in {"/", "/incidents", "/analytics", "/mobile"}:
        response.headers.setdefault("Cache-Control", "no-cache, no-store, must-revalidate")
    if path == "/static/mobile/sw.js":
        response.headers["Service-Worker-Allowed"] = "/"
    return response


@app.middleware("http")
async def local_only(request: Request, call_next):
    if not _local_request_allowed(request.client, request.headers, request.method):
        return _apply_security_headers(JSONResponse({"error": "Local access only"}, status_code=403), request.url.path)
    response = await call_next(request)
    return _apply_security_headers(response, request.url.path)


app.mount("/static", StaticFiles(directory=static_dir), name="static")
app.mount("/events-media", StaticFiles(directory=settings.snapshot_dir), name="events-media")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(static_dir / "index.html")


@app.get("/incidents")
async def incidents_page() -> FileResponse:
    return FileResponse(static_dir / "incidents.html")


@app.get("/analytics")
async def analytics_page() -> FileResponse:
    return FileResponse(static_dir / "analytics.html")


@app.get("/mobile")
async def mobile_page() -> FileResponse:
    return FileResponse(static_dir / "mobile" / "index.html")


@app.get("/favicon.ico")
async def favicon() -> Response:
    icon = static_dir / "mobile" / "icon-192.png"
    if icon.is_file():
        return FileResponse(icon, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})
    return Response(status_code=204)


@app.websocket("/ws/monitoring")
async def websocket_monitoring(websocket: WebSocket):
    if not _local_request_allowed(websocket.client, websocket.headers):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    last_stamp = None
    last_sent = 0.0
    try:
        while True:
            stamp = service.get_monitoring_stamp()
            now = time.monotonic()
            if stamp != last_stamp or (now - last_sent) >= 1.25:
                payload = await run_in_threadpool(service.get_monitoring_snapshot)
                await websocket.send_json(payload)
                last_stamp = stamp
                last_sent = now
            await asyncio.sleep(0.15)
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    except Exception:
        pass


@app.websocket("/ws/ingest/{stream_name}")
async def websocket_ingest(websocket: WebSocket, stream_name: str):
    if stream_name not in {"inside", "outside"} or not _local_request_allowed(websocket.client, websocket.headers):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        while True:
            frame_bytes = await websocket.receive_bytes()
            if not frame_bytes:
                await websocket.send_json({"success": False, "error": "Empty frame payload"})
                continue
            if len(frame_bytes) > settings.frame_max_bytes:
                await websocket.send_json({"success": False, "error": "Frame exceeds size limit"})
                continue
            res = await run_in_threadpool(service.ingest_client_frame, stream_name, frame_bytes)
            await websocket.send_json(
                {
                    "success": bool(res.get("success")),
                    "error": res.get("error"),
                }
            )
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    except Exception:
        pass


@app.get("/api/health")
async def health_check() -> JSONResponse:
    storage = service.storage_status()
    return JSONResponse(
        {
            "status": "ok" if storage["ok"] else "degraded",
            "started": service.state.started,
            "enabled": service.state.input.enabled,
            "mode": service.state.input.mode,
            "storage": storage,
        }
    )


@app.get("/api/monitoring/snapshot")
@app.get("/api/snapshot")
async def get_snapshot() -> JSONResponse:
    return JSONResponse(service.get_monitoring_snapshot())


@app.get("/api/state")
async def get_state() -> JSONResponse:
    return JSONResponse(service.get_state())


@app.get("/api/input-config")
async def get_input_config() -> JSONResponse:
    return JSONResponse(service.get_input_config())


@app.post("/api/input-config")
async def update_input_config(payload: InputConfigPayload) -> JSONResponse:
    try:
        config = await run_in_threadpool(
            service.configure_inputs,
            mode=payload.mode,
            inside_source=payload.inside_source,
            outside_source=payload.outside_source,
            restrict_paths=True,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse({"message": "Input mode updated", "config": config})


@app.get("/api/events")
async def get_events(
    limit: int = 8,
    risk_level: str | None = None,
    category: str | None = None,
    search: str | None = None,
) -> JSONResponse:
    return JSONResponse(
        {
            "events": service.get_recent_events(
                limit=limit,
                risk_level=risk_level,
                category=category,
                search=search,
            )
        }
    )


@app.get("/api/events/export-csv")
async def export_events_csv(
    risk_level: str | None = None,
    category: str | None = None,
    search: str | None = None,
) -> PlainTextResponse:
    csv_data = service.export_events_csv(
        risk_level=risk_level,
        category=category,
        search=search,
    )
    return PlainTextResponse(
        csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=incidents_export.csv"},
    )


@app.post("/api/events/{event_id}/acknowledge")
async def acknowledge_event(event_id: int) -> JSONResponse:
    success = service.acknowledge_event(event_id)
    if not success:
        return JSONResponse({"error": "Event not found or already acknowledged"}, status_code=404)
    return JSONResponse({"message": "Event acknowledged successfully", "event_id": event_id})


@app.get("/api/analytics")
async def get_analytics() -> JSONResponse:
    return JSONResponse(service.get_analytics())


@app.post("/api/upload/preflight")
async def upload_preflight(payload: PreflightPayload) -> JSONResponse:
    try:
        hit = await run_in_threadpool(service.preflight_upload_hash, payload.stream_name, payload.sha256)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if hit is None:
        return JSONResponse({"found": False})
    return JSONResponse(hit)


@app.post("/api/upload/{stream_name}")
async def upload_recording(stream_name: str, request: Request, filename: str = "") -> JSONResponse:
    if stream_name not in {"inside", "outside"}:
        return JSONResponse({"error": "Invalid stream name. Must be 'inside' or 'outside'."}, status_code=400)
    try:
        length = request.headers.get("content-length")
        if length is not None:
            try:
                parsed_len = int(length)
            except ValueError:
                return JSONResponse({"error": "Invalid Content-Length header"}, status_code=400)
            if parsed_len > settings.upload_max_bytes:
                return JSONResponse({"error": "Upload exceeds configured limit"}, status_code=413)
        upload_result = await service.save_uploaded_recording_stream(
            stream_name=stream_name,
            filename=filename,
            stream=request.stream(),
        )
    except ValueError as exc:
        msg = str(exc)
        status_code = 413 if "too large" in msg.lower() else 400
        return JSONResponse({"error": msg}, status_code=status_code)
    except Exception:
        logger.exception("Unhandled error during %s upload", stream_name)
        return JSONResponse({"error": "Upload failed due to an internal error"}, status_code=500)
    return JSONResponse(
        {
            "message": "Recording uploaded (instant reuse)" if upload_result.get("deduplicated") else "Recording uploaded",
            "path": upload_result["path"],
            "stream": stream_name,
            "deduplicated": upload_result.get("deduplicated", False),
            "validation": upload_result["validation"],
            "bundle": upload_result["bundle"],
        }
    )


@app.get("/api/media-library")
async def get_media_library() -> JSONResponse:
    library = await run_in_threadpool(service.list_media_library)
    return JSONResponse(library)


@app.get("/api/cameras")
async def get_cameras() -> JSONResponse:
    cameras = await run_in_threadpool(service.list_cameras)
    return JSONResponse({"cameras": cameras})


@app.post("/api/playback")
async def update_playback(payload: PlaybackPayload) -> JSONResponse:
    try:
        playback = await run_in_threadpool(
            service.set_playback_controls,
            speed=payload.speed,
            seek_sec=payload.seek_sec,
            loop=payload.loop,
            replay=payload.replay,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse({"playback": playback})


@app.post("/api/recorded/fast-scan")
async def fast_scan_recorded(payload: FastScanPayload) -> JSONResponse:
    try:
        report = await run_in_threadpool(
            service.run_fast_recorded_scan,
            payload.inside_source or "",
            payload.outside_source or "",
            payload.sample_hz,
            True,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception:
        logger.exception("Unhandled error during recorded fast scan")
        return JSONResponse({"error": "Fast scan failed"}, status_code=500)
    return JSONResponse(report)


@app.get("/api/settings")
async def get_runtime_settings() -> JSONResponse:
    return JSONResponse(service.get_runtime_settings())


@app.post("/api/settings")
async def update_runtime_settings(payload: RuntimeSettingsPayload) -> JSONResponse:
    try:
        updated = await run_in_threadpool(
            service.update_runtime_settings,
            outside_profile=payload.outside_profile,
            yolo_confidence=payload.yolo_confidence,
            ear_threshold=payload.ear_threshold,
            event_snapshots_enabled=payload.event_snapshots_enabled,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse({"settings": updated})


@app.post("/api/calibrate-inside")
async def calibrate_inside() -> JSONResponse:
    res = await run_in_threadpool(service.start_inside_calibration, 20)
    return JSONResponse(res)


@app.get("/api/export-bundle")
async def export_session_bundle() -> Response:
    zip_bytes = await run_in_threadpool(service.export_session_bundle_bytes)
    return Response(
        zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=session_audit_bundle.zip"},
    )


@app.post("/api/feed-frame/{stream_name}")
async def feed_client_frame(stream_name: str, request: Request) -> JSONResponse:
    if stream_name not in {"inside", "outside"}:
        return JSONResponse({"error": "Invalid stream name. Must be 'inside' or 'outside'"}, status_code=400)
    try:
        chunks = bytearray()
        async for chunk in request.stream():
            chunks.extend(chunk)
            if len(chunks) > settings.frame_max_bytes:
                return JSONResponse({"error": "Frame exceeds size limit"}, status_code=413)
        if not chunks:
            return JSONResponse({"error": "Empty frame payload"}, status_code=400)
        res = await run_in_threadpool(service.ingest_client_frame, stream_name, bytes(chunks))
        return JSONResponse(res, status_code=200 if res.get("success") else 400)
    except Exception:
        logger.exception("Unhandled error ingesting %s client frame", stream_name)
        return JSONResponse({"error": "Frame ingestion failed"}, status_code=500)


@app.post("/api/control")
async def control_processing(payload: ControlPayload) -> JSONResponse:
    action = payload.action.lower().strip()
    if action == "stop":
        config = await run_in_threadpool(service.pause_processing)
        return JSONResponse({"message": "Processing stopped", "config": config})
    if action == "start":
        config = await run_in_threadpool(service.resume_processing)
        return JSONResponse({"message": "Processing started", "config": config})
    return JSONResponse({"error": "Action must be 'start' or 'stop'."}, status_code=400)


@app.get("/stream/{stream_name}")
@app.get("/api/stream/{stream_name}")
async def stream(stream_name: str, request: Request):
    global _active_streams
    if stream_name not in {"inside", "outside"}:
        return PlainTextResponse("Invalid stream", status_code=404)
    with _stream_slot_lock:
        if _active_streams >= settings.max_stream_connections:
            return PlainTextResponse("Too many active video streams", status_code=503)
        _active_streams += 1

    async def _guarded_stream():
        global _active_streams
        last_id = -1
        last_sent = 0.0
        service.register_stream_viewer(stream_name, 1)
        try:
            while not service._stop_event.is_set():
                if await request.is_disconnected():
                    break
                payload, last_id, last_sent = await run_in_threadpool(
                    service.wait_next_frame, stream_name, last_id, last_sent, 0.25
                )
                if payload:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"
        except asyncio.CancelledError:
            pass
        finally:
            service.register_stream_viewer(stream_name, -1)
            with _stream_slot_lock:
                _active_streams = max(0, _active_streams - 1)

    return StreamingResponse(
        _guarded_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "X-Accel-Buffering": "no",
        },
    )
