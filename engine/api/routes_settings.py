"""REST API routes for hybrid STT settings and localhost-only in-memory runtime secrets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from engine.api.routes_remote import is_localhost_host
from engine.audio.stt_remote import (
    RuntimeSecretsStore,
    SttConfigStore,
    SttSettings,
    SttSettingsResponse,
)


class RuntimeSecretsSyncRequest(BaseModel):
    """Payload sent by desktop app at startup to sync OS Keychain secrets into Python RAM."""

    stt_keys: dict[str, str | None] = Field(default_factory=dict, repr=False)
    llm_keys: dict[str, str | None] = Field(default_factory=dict, repr=False)


class RuntimeSecretsStatusResponse(BaseModel):
    """Non-sensitive summary of which providers currently have keys in RAM."""

    stt_providers_loaded: list[str] = Field(default_factory=list)
    llm_providers_loaded: list[str] = Field(default_factory=list)


def create_settings_router(
    *,
    workspace_dir: Path,
    secrets_store: RuntimeSecretsStore,
) -> APIRouter:
    """Build FastAPI router for STT settings and localhost-only in-memory runtime secrets."""
    router = APIRouter(prefix="/api/settings", tags=["settings"])
    stt_store = SttConfigStore(workspace_dir)

    def require_localhost(request: Request) -> None:
        client_host = request.client.host if request.client else None
        if not is_localhost_host(client_host):
            raise HTTPException(
                status_code=403,
                detail="Bu uç nokta yalnızca yerel makineden (localhost) erişilebilir.",
            )

    @router.get("/stt", response_model=SttSettingsResponse)
    def get_stt_settings() -> SttSettingsResponse:
        """Return persisted STT configuration and whether a runtime key is loaded for its provider."""
        cfg = stt_store.load()
        has_key = bool(secrets_store.get_stt_key(cfg.provider))
        return SttSettingsResponse(**cfg.model_dump(), has_runtime_key=has_key)

    @router.post("/stt", response_model=SttSettingsResponse)
    def update_stt_settings(payload: SttSettings) -> SttSettingsResponse:
        """Persist STT settings to workspace_data/config.json (never stores API keys)."""
        saved = stt_store.save(payload)
        has_key = bool(secrets_store.get_stt_key(saved.provider))
        return SttSettingsResponse(**saved.model_dump(), has_runtime_key=has_key)

    @router.post(
        "/runtime-secrets",
        response_model=RuntimeSecretsStatusResponse,
        dependencies=[Depends(require_localhost)],
    )
    def sync_runtime_secrets(payload: RuntimeSecretsSyncRequest) -> RuntimeSecretsStatusResponse:
        """Sync OS Keychain API keys into process RAM only (never persisted to disk)."""
        status: dict[str, Any] = secrets_store.update_bulk(
            stt_keys=payload.stt_keys,
            llm_keys=payload.llm_keys,
        )
        return RuntimeSecretsStatusResponse(**status)

    @router.get(
        "/runtime-secrets/status",
        response_model=RuntimeSecretsStatusResponse,
        dependencies=[Depends(require_localhost)],
    )
    def get_runtime_secrets_status() -> RuntimeSecretsStatusResponse:
        """Return which providers currently have keys in RAM (never returns key values)."""
        return RuntimeSecretsStatusResponse(**secrets_store.status())

    return router
