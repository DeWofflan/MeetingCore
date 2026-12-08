"""FastAPI routes for vault configuration, staging inspection, BYOK analysis, and human promotion."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from engine.adapters.config import VaultConfig, VaultConfigStore
from engine.adapters.ports import PromotionResult, VaultZone, ZoneSecurityError
from engine.adapters.protocol_loader import ProtocolLoader
from engine.analysis.byok_runner import (
    ByokConfig,
    ByokConfigurationError,
    ByokProvider,
    ByokRunner,
)
from engine.analysis.schemas import StagingAnalysisPayload
from engine.analysis.staging_writer import StagingWriter
from engine.audio.bookmarks import load_job_bookmarks
from engine.mcp.server import format_transcript_lines
from engine.queue.models import Job, JobStatus
from engine.queue.store import JobStore


class VaultConfigUpdateRequest(BaseModel):
    """Request payload for updating the local 3-zone vault path."""

    vault_path: str = Field(..., min_length=1)
    auto_git_commit: bool = True


class AnalyzeJobRequest(BaseModel):
    """Request payload to trigger optional BYOK / local Ollama analysis."""

    provider: ByokProvider = "ollama"
    model: str = "llama3.1"
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)


class ApproveJobRequest(BaseModel):
    """Request payload for human-approved promotion from 02_Staging to 03_Approved."""

    commit_message: str | None = None
    auto_git_commit: bool | None = None


def create_analysis_router(
    *,
    store: JobStore,
    workspace_dir: Path,
    protocols_dir: Path | None = None,
) -> APIRouter:
    """Build the FastAPI router for vault config, staging reads, BYOK analysis, and approval."""
    router = APIRouter(prefix="/api", tags=["vault-and-analysis"])
    config_store = VaultConfigStore(workspace_dir)
    protocol_loader = ProtocolLoader(protocols_dir)

    def _run_byok_background(
        job_id: str,
        title: str,
        transcript_path: Path,
        byok_cfg: ByokConfig,
    ) -> None:
        try:
            raw_transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
            transcript_text = format_transcript_lines(raw_transcript)
            bookmarks = load_job_bookmarks(workspace_dir / "recordings", job_id)
            if bookmarks:
                bm_lines = [
                    f"- {b.get('timestamp_str', '[00:00]')} [{b.get('label', 'Not')}] {b.get('note', '')}".strip()
                    for b in bookmarks
                ]
                transcript_text = (
                    f"{transcript_text}\n\n## Canlı Yer İmleri (Bookmarks)\n"
                    + "\n".join(bm_lines)
                )
            protocol_bundle = protocol_loader.load()
            adapter = config_store.get_adapter()
            approved_docs = adapter.read_context(zone=VaultZone.APPROVED.value, max_items=10)
            approved_context = "\n\n".join(
                f"### {doc.relative_path}\n{doc.content[:2000]}"
                for doc in approved_docs
            )

            runner = ByokRunner(config=byok_cfg)
            result = runner.run_two_pass(
                job_id=job_id,
                title=title,
                transcript_text=transcript_text,
                protocol_text=protocol_bundle.combined_instructions,
                approved_context=approved_context,
            )

            writer = StagingWriter(sink=adapter, store=store)
            writer.write_structured(
                job_id=job_id,
                summary=result.summary,
                gaps=result.gaps,
                self_audit=result.self_audit,
            )
        except Exception as exc:
            store.update_job(
                job_id,
                status=JobStatus.FAILED,
                error_message=f"BYOK analiz hatası: {exc}",
            )

    @router.get("/vault/config", response_model=VaultConfig)
    def get_vault_config() -> VaultConfig:
        """Return the configured local 3-zone vault path (defaults to workspace_data/vault/)."""
        return config_store.load()

    @router.post("/vault/config", response_model=VaultConfig)
    def update_vault_config(payload: VaultConfigUpdateRequest) -> VaultConfig:
        """Update and persist the local 3-zone vault path in workspace_data/config.json."""
        try:
            return config_store.save(
                vault_path=payload.vault_path,
                auto_git_commit=payload.auto_git_commit,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Vault yapılandırması kaydedilemedi: {exc}",
            ) from exc

    @router.get("/jobs/{job_id}/staging", response_model=StagingAnalysisPayload)
    def get_job_staging(job_id: str) -> StagingAnalysisPayload:
        """Return staged draft Markdown files and structured gap/self-audit results."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        try:
            adapter = config_store.get_adapter()
            writer = StagingWriter(sink=adapter, store=store)
            payload = writer.read_staging_payload(job_id)
        except ZoneSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if payload is None:
            raise HTTPException(
                status_code=404,
                detail=f"Bu iş için henüz 02_Staging çıktısı yok: {job_id}",
            )
        return payload

    @router.post("/jobs/{job_id}/analyze", response_model=Job, status_code=202)
    def analyze_job(
        job_id: str,
        payload: AnalyzeJobRequest,
        background_tasks: BackgroundTasks,
    ) -> Job:
        """Trigger optional two-pass BYOK / Ollama analysis in the background."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")

        transcript_path = workspace_dir / "jobs" / job_id / "transcript.json"
        if not transcript_path.exists():
            raise HTTPException(
                status_code=409,
                detail=f"Analiz için önce ses transkripti üretilmelidir: {job_id}",
            )

        byok_cfg = ByokConfig(
            provider=payload.provider,
            model=payload.model,
            base_url=payload.base_url,
            api_key=payload.api_key,
            temperature=payload.temperature,
        )
        # Validate configuration eagerly before accepting the background job
        try:
            ByokRunner(config=byok_cfg)._validate_config()
        except ByokConfigurationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        updated = store.update_job(
            job_id,
            status=JobStatus.ANALYZING,
            progress=10,
            error_message=None,
        )
        assert updated is not None

        background_tasks.add_task(
            _run_byok_background,
            job_id,
            job.title,
            transcript_path,
            byok_cfg,
        )
        return updated

    @router.post("/jobs/{job_id}/approve", response_model=PromotionResult)
    def approve_job(
        job_id: str,
        payload: ApproveJobRequest | None = None,
    ) -> PromotionResult:
        """Promote human-approved files from 02_Staging/{job_id}/ into 03_Approved/."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")

        req = payload or ApproveJobRequest()
        cfg = config_store.load()
        auto_commit = (
            req.auto_git_commit
            if req.auto_git_commit is not None
            else cfg.auto_git_commit
        )

        adapter = config_store.get_adapter()
        try:
            return adapter.approve_and_promote(
                job_id,
                commit_message=req.commit_message,
                auto_git_commit=auto_commit,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ZoneSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return router
