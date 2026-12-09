"""FastAPI entry point for the MeetingCore deterministic core engine."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from engine.analysis.live_copilot import LiveCopilotEngine
from engine.api.preflight import PreflightChecker, PreflightReport
from engine.api.routes_analysis import create_analysis_router
from engine.api.routes_copilot import create_copilot_router
from engine.api.routes_jobs import create_jobs_router
from engine.api.routes_remote import (
    RemotePinManager,
    create_remote_router,
    is_localhost_host,
)
from engine.api.routes_settings import create_settings_router
from engine.api.routes_speakers import create_speakers_router
from engine.audio.live_stream import LiveAudioTap
from engine.audio.recorder import DualTrackRecorder
from engine.audio.stt_remote import RuntimeSecretsStore, SttConfigStore
from engine.audio.voiceprint import SpeakerProfileStore
from engine.queue.pipeline import AudioPipeline
from engine.queue.store import JobStore
from engine.queue.worker import JobWorker

ALLOWED_ORIGINS = [
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def _is_lan_allowed_path(path: str) -> bool:
    """Return True for endpoints intentionally exposed to PIN-protected LAN clients."""
    return (
        path == "/remote"
        or path.startswith("/remote/")
        or path.startswith("/api/remote/")
        or path == "/ws/status"
    )


class LocalhostOnlyMiddleware:
    """Restrict desktop/admin API endpoints to localhost when listening on 0.0.0.0."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        client_host = client[0] if client else None
        path = scope.get("path", "")
        method = str(scope.get("method", "")).upper()

        if scope_type == "http" and method == "OPTIONS":
            await self.app(scope, receive, send)
            return

        if not is_localhost_host(client_host) and not _is_lan_allowed_path(path):
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 4403})
                return
            response = JSONResponse(
                status_code=403,
                content={
                    "detail": "Bu uç nokta yalnızca yerel makineden (localhost) erişilebilir."
                },
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


def create_app(
    *,
    workspace_dir: Path | None = None,
    pipeline: AudioPipeline | None = None,
    start_worker: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    project_root = Path(__file__).resolve().parents[2]
    resolved_workspace = Path(workspace_dir) if workspace_dir else (project_root / "workspace_data")
    recordings_root = resolved_workspace / "recordings"
    db_path = resolved_workspace / "meetingcore.db"

    job_store = JobStore(db_path=db_path)
    speaker_store = SpeakerProfileStore(voiceprints_dir=resolved_workspace / "voiceprints")
    secrets_store = RuntimeSecretsStore()
    job_worker = JobWorker(
        store=job_store,
        pipeline=pipeline,
        workspace_dir=resolved_workspace,
        secrets_store=secrets_store,
    )
    recorder = DualTrackRecorder(
        store=job_store,
        worker=job_worker,
        recordings_root=recordings_root,
    )
    stt_config_store = SttConfigStore(resolved_workspace)
    copilot_engine = LiveCopilotEngine(
        workspace_dir=resolved_workspace,
        recordings_root=recordings_root,
    )
    live_tap = LiveAudioTap(
        stt_config_store=stt_config_store,
        secrets_store=secrets_store,
        on_live_line=copilot_engine.add_live_line,
    )
    recorder.attach_live_tap(live_tap)
    recorder.register_session_hook(copilot_engine)
    pin_manager = RemotePinManager()
    static_remote_dir = project_root / "engine" / "static" / "remote"

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        job_store.recover_interrupted_jobs()
        if start_worker:
            job_worker.start()
        try:
            yield
        finally:
            live_tap.stop()
            recorder.shutdown()
            job_worker.stop()

    application = FastAPI(
        title="MeetingCore Engine",
        version="0.5.0",
        description="Deterministic local-first core engine for MeetingCore.",
        lifespan=lifespan,
    )

    application.state.workspace_dir = resolved_workspace
    application.state.job_store = job_store
    application.state.speaker_store = speaker_store
    application.state.secrets_store = secrets_store
    application.state.job_worker = job_worker
    application.state.recorder = recorder
    application.state.copilot_engine = copilot_engine
    application.state.live_tap = live_tap
    application.state.pin_manager = pin_manager

    application.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    application.add_middleware(LocalhostOnlyMiddleware)

    @application.get("/health")
    def health() -> dict[str, Any]:
        """Lightweight liveness probe for desktop sidecar supervision."""
        return {
            "status": "ok",
            "service": "meetingcore-engine",
            "pid": os.getpid(),
        }

    @application.get("/api/preflight", response_model=PreflightReport)
    def preflight() -> PreflightReport:
        """Run startup self-check and return hardware/environment diagnostics."""
        return PreflightChecker(
            workspace_dir=resolved_workspace,
            secrets_store=secrets_store,
        ).run()

    application.include_router(
        create_settings_router(
            workspace_dir=resolved_workspace,
            secrets_store=secrets_store,
        )
    )
    application.include_router(
        create_jobs_router(
            store=job_store,
            worker=job_worker,
            recorder=recorder,
            recordings_root=recordings_root,
            workspace_dir=resolved_workspace,
            speaker_store=speaker_store,
        )
    )
    application.include_router(
        create_speakers_router(
            store=speaker_store,
            model_cache_dir=resolved_workspace / "models" / "ecapa_tdnn",
            job_store=job_store,
            workspace_dir=resolved_workspace,
        )
    )
    application.include_router(
        create_analysis_router(
            store=job_store,
            workspace_dir=resolved_workspace,
            protocols_dir=project_root / "protocols",
            secrets_store=secrets_store,
            speaker_store=speaker_store,
        )
    )
    application.include_router(
        create_copilot_router(
            copilot=copilot_engine,
            live_tap=live_tap,
            job_store=job_store,
            workspace_dir=resolved_workspace,
            recordings_root=recordings_root,
            secrets_store=secrets_store,
        )
    )
    application.include_router(
        create_remote_router(
            store=job_store,
            worker=job_worker,
            recorder=recorder,
            recordings_root=recordings_root,
            pin_manager=pin_manager,
            static_remote_dir=static_remote_dir,
        )
    )

    return application


app = create_app()
