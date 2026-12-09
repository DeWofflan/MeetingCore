"""LAN remote control, PIN authentication, live bookmarks, WebSocket status, and PWA routes."""

from __future__ import annotations

import asyncio
import os
import secrets
import shutil
import socket
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from engine.api.routes_jobs import (
    ALLOWED_AUDIO_EXTENSIONS,
    RecorderJobResponse,
    RecorderStartRequest,
    RecorderStopRequest,
)
from engine.audio.bookmarks import BookmarkItem, BookmarkStore
from engine.audio.recorder import (
    DualTrackRecorder,
    RecorderStatus,
    convert_to_16k_mono_wav,
    probe_wav_duration,
)
from engine.queue.models import Job, JobStatus
from engine.queue.store import JobStore
from engine.queue.worker import JobWorker

LOCALHOST_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


class BookmarkCreateRequest(BaseModel):
    """Payload to add a live timestamped bookmark during an active recording."""

    label: str = Field(default="Önemli An", min_length=1, max_length=64)
    note: str = Field(default="", max_length=500)


class RemoteInfoResponse(BaseModel):
    """Connection details for pairing a mobile device over the local network."""

    lan_ip: str
    port: int
    remote_url: str
    ws_url: str
    remote_pin: str


class LiveStatusSnapshot(BaseModel):
    """Snapshot pushed over WebSocket and returned by /api/remote/status."""

    type: str = "status"
    timestamp_utc: str
    recorder: RecorderStatus
    jobs: list[Job]
    bookmarks: list[BookmarkItem]


class RemotePinManager:
    """Thread-safe 6-digit numeric PIN generator and verifier for LAN remote control."""

    def __init__(self, initial_pin: str | None = None) -> None:
        self._lock = threading.RLock()
        self._pin = initial_pin if initial_pin else self._generate_pin()

    @staticmethod
    def _generate_pin() -> str:
        return f"{secrets.randbelow(1_000_000):06d}"

    @property
    def current_pin(self) -> str:
        with self._lock:
            return self._pin

    def verify(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        cleaned = candidate.strip()
        with self._lock:
            return secrets.compare_digest(self._pin, cleaned)

    def rotate(self) -> str:
        with self._lock:
            previous = self._pin
            new_pin = self._generate_pin()
            while new_pin == previous:
                new_pin = self._generate_pin()
            self._pin = new_pin
            return new_pin


def detect_lan_ip() -> str:
    """Detect the active local LAN IPv4 address without sending external traffic."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.2)
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass

    try:
        hostname_ip = socket.gethostbyname(socket.gethostname())
        if hostname_ip and not hostname_ip.startswith("127."):
            return hostname_ip
    except OSError:
        pass

    return "127.0.0.1"


def is_localhost_host(host: str | None) -> bool:
    """Return True if the connecting client host belongs to the local machine."""
    if not host:
        return False
    normalized = host.strip().lower()
    if normalized in LOCALHOST_HOSTS:
        return True
    if normalized == "0:0:0:0:0:0:0:1":
        return True
    if normalized.startswith("127.") or normalized.startswith("::ffff:127."):
        return True
    return False


def _resolve_active_port(request: Request) -> int:
    if request.url.port:
        return int(request.url.port)
    env_port = os.environ.get("MEETINGCORE_PORT", "").strip()
    if env_port.isdigit():
        return int(env_port)
    return 8765


def create_remote_router(
    *,
    store: JobStore,
    worker: JobWorker,
    recorder: DualTrackRecorder,
    recordings_root: Path,
    pin_manager: RemotePinManager,
    static_remote_dir: Path,
) -> APIRouter:
    """Build the FastAPI router for bookmarks, PIN-protected LAN control, WebSocket, and PWA."""
    router = APIRouter(tags=["remote-and-bookmarks"])
    bookmark_store = BookmarkStore(recordings_root=recordings_root)

    def require_localhost(request: Request) -> None:
        client_host = request.client.host if request.client else None
        if not is_localhost_host(client_host):
            raise HTTPException(
                status_code=403,
                detail="Bu uç nokta yalnızca yerel makineden (localhost) erişilebilir.",
            )

    def require_remote_pin(
        x_remote_pin: str | None = Header(default=None, alias="X-Remote-Pin"),
    ) -> None:
        if not pin_manager.verify(x_remote_pin):
            raise HTTPException(
                status_code=401,
                detail="Geçersiz veya eksik X-Remote-Pin başlığı.",
            )

    def _build_remote_info(request: Request) -> RemoteInfoResponse:
        lan_ip = detect_lan_ip()
        port = _resolve_active_port(request)
        return RemoteInfoResponse(
            lan_ip=lan_ip,
            port=port,
            remote_url=f"http://{lan_ip}:{port}/remote",
            ws_url=f"ws://{lan_ip}:{port}/ws/status",
            remote_pin=pin_manager.current_pin,
        )

    def _build_status_snapshot() -> LiveStatusSnapshot:
        rec_status = recorder.status()
        active_bookmarks: list[BookmarkItem] = []
        if rec_status.job_id:
            active_bookmarks = bookmark_store.list_bookmarks(rec_status.job_id)
        jobs = store.list_jobs()[:20]
        return LiveStatusSnapshot(
            type="status",
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            recorder=rec_status,
            jobs=jobs,
            bookmarks=active_bookmarks,
        )

    def _add_live_bookmark(
        payload: BookmarkCreateRequest,
        *,
        source: str,
    ) -> BookmarkItem:
        rec_status = recorder.status()
        if rec_status.state == "idle" or not rec_status.job_id:
            raise HTTPException(
                status_code=409,
                detail="Aktif kayıt yok. Yer imi eklemek için önce kaydı başlatın.",
            )
        src = "remote" if source == "remote" else "desktop"
        return bookmark_store.add_bookmark(
            job_id=rec_status.job_id,
            timestamp_sec=rec_status.elapsed_sec,
            label=payload.label,
            note=payload.note,
            source=src,
        )

    def _handle_audio_upload(
        *,
        file: UploadFile,
        title: str | None,
        auto_enqueue: bool,
    ) -> Job:
        original_name = (file.filename or "audio.wav").strip()
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_AUDIO_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
            raise HTTPException(
                status_code=400,
                detail=f"Desteklenmeyen ses formatı '{suffix}'. Desteklenenler: {allowed}",
            )

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job_dir = recordings_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        raw_path = job_dir / f"original{suffix}"
        normalized_path = job_dir / "audio_16k.wav"

        try:
            with raw_path.open("wb") as out_file:
                shutil.copyfileobj(file.file, out_file)
        finally:
            file.file.close()

        if raw_path.stat().st_size == 0:
            raise HTTPException(status_code=400, detail="Yüklenen ses dosyası boş.")

        try:
            convert_to_16k_mono_wav(raw_path, normalized_path)
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Ses dosyası 16kHz mono WAV formatına dönüştürülemedi: {exc}",
            ) from exc

        duration_sec = probe_wav_duration(normalized_path)
        job_title = (title or "").strip() or Path(original_name).stem or job_id
        initial_status = JobStatus.QUEUED if auto_enqueue else JobStatus.PAUSED

        job = store.create_job(
            job_id=job_id,
            title=job_title,
            source_type="uploaded_file",
            status=initial_status,
            audio_dir=str(job_dir),
            merged_path=str(normalized_path),
            duration_sec=duration_sec,
        )
        if auto_enqueue:
            worker.notify()
        return job

    # ── Live Bookmarks (Desktop + Job Inspection) ──────────────────────────

    @router.post("/api/recorder/bookmark", response_model=BookmarkItem, status_code=201)
    def add_desktop_bookmark(payload: BookmarkCreateRequest) -> BookmarkItem:
        """Add a timestamped bookmark to the currently active recording."""
        return _add_live_bookmark(payload, source="desktop")

    @router.get("/api/recorder/bookmarks", response_model=list[BookmarkItem])
    def get_active_bookmarks() -> list[BookmarkItem]:
        """List bookmarks for the currently active recording (empty if idle)."""
        rec_status = recorder.status()
        if not rec_status.job_id:
            return []
        return bookmark_store.list_bookmarks(rec_status.job_id)

    @router.get("/api/jobs/{job_id}/bookmarks", response_model=list[BookmarkItem])
    def get_job_bookmarks(job_id: str) -> list[BookmarkItem]:
        """Return all live bookmarks saved for a specific job."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        return bookmark_store.list_bookmarks(job_id)

    # ── Localhost-only Pairing Info & PIN Rotation ─────────────────────────

    @router.get(
        "/api/remote/info",
        response_model=RemoteInfoResponse,
        dependencies=[Depends(require_localhost)],
    )
    def get_remote_info(request: Request) -> RemoteInfoResponse:
        """Return LAN URL and current 6-digit PIN (accessible from localhost only)."""
        return _build_remote_info(request)

    @router.post(
        "/api/remote/rotate-pin",
        response_model=RemoteInfoResponse,
        dependencies=[Depends(require_localhost)],
    )
    def rotate_remote_pin(request: Request) -> RemoteInfoResponse:
        """Generate a new 6-digit LAN PIN, invalidating the previous one."""
        pin_manager.rotate()
        return _build_remote_info(request)

    # ── PIN-Protected LAN Remote Control Endpoints ─────────────────────────

    @router.post(
        "/api/remote/verify-pin",
        dependencies=[Depends(require_remote_pin)],
    )
    def remote_verify_pin() -> dict[str, bool]:
        """Verify X-Remote-Pin header for the mobile PWA login screen."""
        return {"valid": True}

    @router.get(
        "/api/remote/status",
        response_model=LiveStatusSnapshot,
        dependencies=[Depends(require_remote_pin)],
    )
    def remote_status() -> LiveStatusSnapshot:
        """Return current recorder status, recent jobs, and active bookmarks."""
        return _build_status_snapshot()

    @router.post(
        "/api/remote/start",
        response_model=RecorderJobResponse,
        dependencies=[Depends(require_remote_pin)],
    )
    def remote_start(payload: RecorderStartRequest | None = None) -> RecorderJobResponse:
        """Start dual-track recording remotely."""
        req = payload or RecorderStartRequest()
        try:
            job, rec_status = recorder.start(
                title=req.title,
                mic_device_index=req.mic_device_index,
                loopback_device_index=req.loopback_device_index,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return RecorderJobResponse(job=job, recorder=rec_status)

    @router.post(
        "/api/remote/pause",
        response_model=RecorderStatus,
        dependencies=[Depends(require_remote_pin)],
    )
    def remote_pause() -> RecorderStatus:
        """Pause the active recording remotely."""
        try:
            return recorder.pause()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post(
        "/api/remote/resume",
        response_model=RecorderStatus,
        dependencies=[Depends(require_remote_pin)],
    )
    def remote_resume() -> RecorderStatus:
        """Resume a paused recording remotely."""
        try:
            return recorder.resume()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post(
        "/api/remote/stop",
        response_model=RecorderJobResponse,
        dependencies=[Depends(require_remote_pin)],
    )
    def remote_stop(payload: RecorderStopRequest | None = None) -> RecorderJobResponse:
        """Stop the active recording remotely and optionally enqueue it."""
        req = payload or RecorderStopRequest()
        try:
            job = recorder.stop(auto_enqueue=req.auto_enqueue)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return RecorderJobResponse(job=job, recorder=recorder.status())

    @router.post(
        "/api/remote/bookmark",
        response_model=BookmarkItem,
        status_code=201,
        dependencies=[Depends(require_remote_pin)],
    )
    def remote_bookmark(payload: BookmarkCreateRequest) -> BookmarkItem:
        """Add a live bookmark from a paired LAN mobile device."""
        return _add_live_bookmark(payload, source="remote")

    @router.post(
        "/api/remote/upload",
        response_model=Job,
        status_code=201,
        dependencies=[Depends(require_remote_pin)],
    )
    def remote_upload(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
        auto_enqueue: bool = Form(default=True),
    ) -> Job:
        """Upload an audio recording from a mobile device directly into the PC job queue."""
        return _handle_audio_upload(
            file=file,
            title=title,
            auto_enqueue=auto_enqueue,
        )

    # ── WebSocket Live Status Broadcast ────────────────────────────────────

    @router.websocket("/ws/status")
    async def ws_live_status(
        websocket: WebSocket,
        pin: str | None = Query(default=None),
    ) -> None:
        """Stream live recorder state, job queue progress, and bookmarks over WebSocket."""
        client_host = websocket.client.host if websocket.client else None
        local_client = is_localhost_host(client_host)

        # Enforce PIN on all non-localhost connections and whenever a PIN param is supplied.
        if pin is not None:
            if not pin_manager.verify(pin):
                await websocket.close(code=4401, reason="Invalid remote PIN")
                return
        elif not local_client:
            await websocket.close(code=4401, reason="Remote PIN required")
            return

        await websocket.accept()
        try:
            # Push an immediate initial snapshot on connect
            await websocket.send_json(_build_status_snapshot().model_dump())

            while True:
                try:
                    incoming = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                    if incoming.strip().lower() in {"ping", "refresh"}:
                        await websocket.send_json(_build_status_snapshot().model_dump())
                except asyncio.TimeoutError:
                    await websocket.send_json(_build_status_snapshot().model_dump())
        except WebSocketDisconnect:
            return
        except Exception:
            return

    # ── Lightweight Static Mobile LAN PWA Routes ───────────────────────────

    def _serve_remote_file(filename: str, media_type: str) -> FileResponse:
        target = (static_remote_dir / filename).resolve()
        try:
            target.relative_to(static_remote_dir.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Geçersiz dosya yolu.") from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"Statik dosya bulunamadı: {filename}")
        return FileResponse(target, media_type=media_type)

    @router.get("/remote", include_in_schema=False)
    @router.get("/remote/", include_in_schema=False)
    def serve_remote_index() -> FileResponse:
        return _serve_remote_file("index.html", "text/html; charset=utf-8")

    @router.get("/remote/manifest.json", include_in_schema=False)
    def serve_remote_manifest() -> FileResponse:
        return _serve_remote_file("manifest.json", "application/manifest+json; charset=utf-8")

    @router.get("/remote/styles.css", include_in_schema=False)
    def serve_remote_styles() -> FileResponse:
        return _serve_remote_file("styles.css", "text/css; charset=utf-8")

    @router.get("/remote/app.js", include_in_schema=False)
    def serve_remote_app_js() -> FileResponse:
        return _serve_remote_file("app.js", "application/javascript; charset=utf-8")

    @router.get("/remote/icon.svg", include_in_schema=False)
    def serve_remote_icon() -> FileResponse:
        return _serve_remote_file("icon.svg", "image/svg+xml")

    return router
