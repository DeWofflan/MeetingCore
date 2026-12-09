"""Localhost-only FastAPI routes and WebSocket stream for Live Co-Pilot Assistant."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from engine.analysis.byok_runner import (
    ByokConfig,
    ByokConfigurationError,
    ByokExecutionError,
    ByokProvider,
)
from engine.analysis.live_copilot import (
    CopilotAnswer,
    CopilotConfig,
    CopilotNotesDocument,
    LiveCopilotEngine,
    QuickActionType,
    load_copilot_notes,
)
from engine.audio.live_stream import LiveAudioTap
from engine.audio.stt_remote import RuntimeSecretsStore, SttConfigStore
from engine.queue.store import JobStore


class CopilotConfigRequest(BaseModel):
    """Update live Co-Pilot session toggles and pulse interval."""

    enabled: bool | None = None
    proactive_enabled: bool | None = None
    pulse_interval_sec: Literal[45, 60, 90] | None = None


class CopilotAskRequest(BaseModel):
    """Interactive question or one-tap quick action against rolling meeting context."""

    question: str | None = None
    quick_action: QuickActionType | None = None
    provider: ByokProvider = "groq"
    model: str = "llama-3.3-70b-versatile"
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)


class CopilotPulseRequest(BaseModel):
    """Trigger a Proactive Pulse check (manual or scheduled)."""

    force: bool = True
    provider: ByokProvider = "groq"
    model: str = "llama-3.3-70b-versatile"
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)


class _CopilotWsHub:
    """Thread-safe WebSocket broadcaster for localhost /ws/copilot clients."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def register(self, ws: WebSocket, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._clients.add(ws)
            self._loop = loop

    def unregister(self, ws: WebSocket) -> None:
        with self._lock:
            self._clients.discard(ws)

    def broadcast_sync(self, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            loop = self._loop
            clients = list(self._clients)
        if not clients or loop is None or loop.is_closed():
            return
        message = {"event": event_type, "data": payload}

        async def _send_all() -> None:
            dead: list[WebSocket] = []
            for ws in clients:
                try:
                    await ws.send_json(message)
                except Exception:  # noqa: BLE001
                    dead.append(ws)
            for ws in dead:
                self.unregister(ws)

        try:
            loop.call_soon_threadsafe(asyncio.create_task, _send_all())
        except RuntimeError:
            pass


def create_copilot_router(
    *,
    copilot: LiveCopilotEngine,
    live_tap: LiveAudioTap,
    job_store: JobStore,
    workspace_dir: Path,
    recordings_root: Path,
    secrets_store: RuntimeSecretsStore,
) -> APIRouter:
    """Build localhost-only REST and WebSocket endpoints for Live Co-Pilot."""
    router = APIRouter(tags=["live-copilot"])
    stt_store = SttConfigStore(workspace_dir)
    ws_hub = _CopilotWsHub()
    copilot.set_event_callback(ws_hub.broadcast_sync)

    def _resolve_byok_config(
        provider: ByokProvider,
        model: str,
        base_url: str | None,
        api_key: str | None,
    ) -> ByokConfig:
        resolved_key = (
            api_key.strip()
            if api_key and api_key.strip()
            else secrets_store.get_llm_key(provider)
        )
        return ByokConfig(
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=resolved_key,
            temperature=0.2,
            timeout_sec=45.0,
        )

    @router.get("/api/copilot/state")
    def get_copilot_state() -> dict[str, Any]:
        """Return live Co-Pilot configuration, rolling summary, live feed, insights, and Q&A."""
        stt_cfg = stt_store.load()
        has_stt_key = bool(stt_cfg.mode == "remote_api" and secrets_store.get_stt_key(stt_cfg.provider))
        state = copilot.get_state(stt_status=live_tap.last_status)
        state["stt_provider"] = stt_cfg.provider if stt_cfg.mode == "remote_api" else "local"
        state["has_stt_key"] = has_stt_key
        return state

    @router.post("/api/copilot/config", response_model=CopilotConfig)
    def update_copilot_config(payload: CopilotConfigRequest) -> CopilotConfig:
        """Enable/disable live Co-Pilot listening and proactive pulse interval."""
        cfg = copilot.update_config(
            enabled=payload.enabled,
            proactive_enabled=payload.proactive_enabled,
            pulse_interval_sec=payload.pulse_interval_sec,
        )
        live_tap.set_enabled(cfg.enabled)
        if cfg.enabled:
            live_tap.start()
        return cfg

    @router.post("/api/copilot/ask", response_model=CopilotAnswer)
    def copilot_ask(payload: CopilotAskRequest) -> CopilotAnswer:
        """Answer an instant user question or execute a quick action from rolling context."""
        byok_cfg = _resolve_byok_config(
            payload.provider,
            payload.model,
            payload.base_url,
            payload.api_key,
        )
        try:
            return copilot.ask(
                byok_cfg=byok_cfg,
                question=payload.question,
                quick_action=payload.quick_action,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ByokConfigurationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ByokExecutionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Canlı asistan yanıtı üretilemedi: {exc}",
            ) from exc

    @router.post("/api/copilot/pulse")
    def copilot_pulse(payload: CopilotPulseRequest | None = None) -> dict[str, Any]:
        """Run a single Proactive Pulse evaluation (returns skipped=True when noise gate triggers)."""
        req = payload or CopilotPulseRequest()
        byok_cfg = _resolve_byok_config(
            req.provider,
            req.model,
            req.base_url,
            req.api_key,
        )
        try:
            insight = copilot.run_proactive_pulse(
                byok_cfg=byok_cfg,
                force=req.force,
            )
            return {
                "skipped": insight is None,
                "insight": insight.model_dump() if insight is not None else None,
            }
        except ByokConfigurationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ByokExecutionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Proaktif nabız çalıştırılamadı: {exc}",
            ) from exc

    @router.get("/api/jobs/{job_id}/copilot-notes", response_model=CopilotNotesDocument)
    def get_job_copilot_notes(job_id: str) -> CopilotNotesDocument:
        """Return saved Co-Pilot insights and Q&A recorded during a meeting job."""
        job = job_store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        return load_copilot_notes(recordings_root, job_id)

    @router.websocket("/ws/copilot")
    async def ws_copilot(websocket: WebSocket) -> None:
        """Localhost-only real-time event stream for live transcript, insights, and answers."""
        await websocket.accept()
        loop = asyncio.get_running_loop()
        ws_hub.register(websocket, loop)
        try:
            await websocket.send_json(
                {
                    "event": "copilot_status",
                    "data": copilot.get_state(stt_status=live_tap.last_status),
                }
            )
            while True:
                # Keep connection alive; ignore client ping frames/messages
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            ws_hub.unregister(websocket)

    return router
