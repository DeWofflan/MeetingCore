"""FastAPI routes for vault configuration, staging inspection, BYOK analysis, and human promotion."""

from __future__ import annotations

import json
from pathlib import Path

from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from engine.adapters.config import VaultConfig, VaultConfigStore
from engine.adapters.ports import PromotionResult, VaultZone, ZoneSecurityError
from engine.adapters.protocol_loader import ProtocolLoader
from engine.analysis.byok_runner import (
    ByokConfig,
    ByokConfigurationError,
    ByokExecutionError,
    ByokProvider,
    ByokRunner,
)
from engine.analysis.identity_extractor import (
    SpeakerCandidate,
    enrich_candidates_with_acoustics,
    extract_deterministic_candidates,
    extract_llm_candidates,
    load_candidates,
    merge_candidates,
    save_candidates_atomic,
)
from engine.analysis.schemas import StagingAnalysisPayload
from engine.analysis.staging_writer import StagingWriter
from engine.audio.bookmarks import load_job_bookmarks
from engine.audio.pipeline_local import (
    TranscriptDocument,
    apply_repaired_turns,
    ensure_transcript_turns,
    rename_speaker_in_transcript,
    save_transcript_atomic,
)
from engine.audio.speaker_clips import (
    enroll_speaker_from_job,
    rematch_speaker_across_jobs,
)
from engine.audio.stt_remote import RuntimeSecretsStore, SttConfigStore
from engine.audio.voiceprint import SpeakerProfileStore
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


class RepairTranscriptRequest(BaseModel):
    """Request payload for optional one-click BYOK contextual transcript repair."""

    provider: ByokProvider = "groq"
    model: str = "llama-3.3-70b-versatile"
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)


class DetectIdentitiesRequest(BaseModel):
    """Optional BYOK settings for Layer 2 contextual speaker identity detection."""

    use_llm: bool = False
    provider: ByokProvider = "groq"
    model: str = "llama-3.3-70b-versatile"
    base_url: str | None = None
    api_key: str | None = Field(default=None, repr=False)


class ApproveCandidateRequest(BaseModel):
    """Human approval options for a detected speaker identity candidate."""

    rename_only: bool = False
    override_name: str | None = None


def create_analysis_router(
    *,
    store: JobStore,
    workspace_dir: Path,
    protocols_dir: Path | None = None,
    secrets_store: RuntimeSecretsStore | None = None,
    speaker_store: SpeakerProfileStore | None = None,
) -> APIRouter:
    """Build the FastAPI router for vault config, staging reads, BYOK analysis, repair, and approval."""
    router = APIRouter(prefix="/api", tags=["vault-and-analysis"])
    config_store = VaultConfigStore(workspace_dir)
    protocol_loader = ProtocolLoader(protocols_dir)
    stt_config_store = SttConfigStore(workspace_dir)
    resolved_secrets = secrets_store or RuntimeSecretsStore()
    resolved_speakers = speaker_store or SpeakerProfileStore(
        voiceprints_dir=workspace_dir / "voiceprints"
    )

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

        resolved_api_key = (
            payload.api_key.strip()
            if payload.api_key and payload.api_key.strip()
            else resolved_secrets.get_llm_key(payload.provider)
        )
        byok_cfg = ByokConfig(
            provider=payload.provider,
            model=payload.model,
            base_url=payload.base_url,
            api_key=resolved_api_key,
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

    @router.post("/jobs/{job_id}/repair", response_model=TranscriptDocument)
    def repair_job_transcript(
        job_id: str,
        payload: RepairTranscriptRequest,
    ) -> TranscriptDocument:
        """Contextually repair STT/phonetic errors in transcript turns via BYOK LLM."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")

        transcript_path = workspace_dir / "jobs" / job_id / "transcript.json"
        if not transcript_path.exists():
            raise HTTPException(
                status_code=409,
                detail=f"Onarım için önce ses transkripti üretilmelidir: {job_id}",
            )

        resolved_api_key = (
            payload.api_key.strip()
            if payload.api_key and payload.api_key.strip()
            else resolved_secrets.get_llm_key(payload.provider)
        )
        byok_cfg = ByokConfig(
            provider=payload.provider,
            model=payload.model,
            base_url=payload.base_url,
            api_key=resolved_api_key,
            temperature=payload.temperature,
            timeout_sec=180.0,
        )
        runner = ByokRunner(config=byok_cfg)
        try:
            runner._validate_config()
        except ByokConfigurationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            raw = json.loads(transcript_path.read_text(encoding="utf-8"))
            doc = ensure_transcript_turns(TranscriptDocument.model_validate(raw))
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Transkript dosyası okunamadı: {exc}",
            ) from exc

        stt_cfg = stt_config_store.load()
        speaker_names = [p.name for p in resolved_speakers.list_profiles()]
        for t in doc.turns:
            if t.speaker and t.speaker not in speaker_names:
                speaker_names.append(t.speaker)

        approved_context = ""
        try:
            adapter = config_store.get_adapter()
            approved_docs = adapter.read_context(zone=VaultZone.APPROVED.value, max_items=5)
            approved_context = "\n\n".join(
                f"### {d.relative_path}\n{d.content[:600]}" for d in approved_docs
            )
        except Exception:  # noqa: BLE001
            approved_context = ""

        try:
            repaired_turns = runner.repair_transcript(
                turns=[t.model_dump() for t in doc.turns],
                vocabulary_prompt=stt_cfg.vocabulary_prompt,
                speakers=speaker_names,
                approved_context=approved_context,
            )
        except ByokConfigurationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ByokExecutionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Bağlamsal onarım sırasında beklenmeyen hata oluştu: {exc}",
            ) from exc

        updated = apply_repaired_turns(doc, repaired_turns)
        save_transcript_atomic(transcript_path, updated)
        return updated

    @router.get("/jobs/{job_id}/candidates", response_model=list[SpeakerCandidate])
    def get_job_candidates(job_id: str) -> list[SpeakerCandidate]:
        """Return persisted speaker identity candidates for a job."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        return load_candidates(workspace_dir / "jobs" / job_id)

    @router.post("/jobs/{job_id}/detect-identities", response_model=list[SpeakerCandidate])
    def detect_job_identities(
        job_id: str,
        payload: DetectIdentitiesRequest | None = None,
    ) -> list[SpeakerCandidate]:
        """Run Layer 1 deterministic rules (+ optional Layer 2 BYOK LLM) and acoustic barrier."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")

        job_dir = workspace_dir / "jobs" / job_id
        transcript_path = job_dir / "transcript.json"
        if not transcript_path.is_file():
            raise HTTPException(
                status_code=409,
                detail=f"Kimlik tespiti için önce transkript üretilmelidir: {job_id}",
            )

        raw = json.loads(transcript_path.read_text(encoding="utf-8"))
        doc = ensure_transcript_turns(TranscriptDocument.model_validate(raw))

        detected = extract_deterministic_candidates(doc)

        req = payload or DetectIdentitiesRequest()
        if req.use_llm:
            resolved_api_key = (
                req.api_key.strip()
                if req.api_key and req.api_key.strip()
                else resolved_secrets.get_llm_key(req.provider)
            )
            byok_cfg = ByokConfig(
                provider=req.provider,
                model=req.model,
                base_url=req.base_url,
                api_key=resolved_api_key,
                temperature=0.1,
                timeout_sec=120.0,
            )
            runner = ByokRunner(config=byok_cfg)
            try:
                runner._validate_config()
                llm_cands = extract_llm_candidates(doc, runner)
                existing_speakers = {c.source_speaker for c in detected}
                for cand in llm_cands:
                    if cand.source_speaker not in existing_speakers:
                        detected.append(cand)
            except Exception:  # noqa: BLE001
                # Deterministic candidates still succeed even if optional LLM fails
                pass

        enriched = enrich_candidates_with_acoustics(
            candidates=detected,
            job_dir=job_dir,
            doc=doc,
            speaker_store=resolved_speakers,
        )
        merged = merge_candidates(load_candidates(job_dir), enriched)
        save_candidates_atomic(job_dir, merged)
        return merged

    @router.post("/jobs/{job_id}/candidates/{candidate_id}/approve")
    def approve_job_candidate(
        job_id: str,
        candidate_id: str,
        payload: ApproveCandidateRequest | None = None,
    ) -> dict[str, Any]:
        """Human-approved candidate promotion: enroll/reinforce voiceprint, rename transcript, preview past matches."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")

        job_dir = workspace_dir / "jobs" / job_id
        transcript_path = job_dir / "transcript.json"
        if not transcript_path.is_file():
            raise HTTPException(status_code=404, detail=f"Transkript bulunamadı: {job_id}")

        candidates = load_candidates(job_dir)
        target_idx = next((i for i, c in enumerate(candidates) if c.candidate_id == candidate_id), -1)
        if target_idx < 0:
            raise HTTPException(status_code=404, detail=f"Aday profil bulunamadı: {candidate_id}")

        cand = candidates[target_idx]
        req = payload or ApproveCandidateRequest()
        final_name = (req.override_name or cand.suggested_name).strip()
        if not final_name:
            raise HTTPException(status_code=400, detail="Onaylanacak konuşmacı adı boş olamaz.")

        profile_data: dict[str, Any] | None = None
        if req.rename_only:
            raw = json.loads(transcript_path.read_text(encoding="utf-8"))
            doc = ensure_transcript_turns(TranscriptDocument.model_validate(raw))
            updated_doc = rename_speaker_in_transcript(
                doc,
                old_name=cand.source_speaker,
                new_name=final_name,
            )
            save_transcript_atomic(transcript_path, updated_doc)
        else:
            try:
                enroll_res = enroll_speaker_from_job(
                    job=job,
                    workspace_dir=workspace_dir,
                    speaker_store=resolved_speakers,
                    source_speaker=cand.source_speaker,
                    target_name=final_name,
                )
                profile_data = enroll_res["profile"].model_dump()
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Ses profili kaydedilemedi: {exc}",
                ) from exc

        updated_cand = cand.model_copy(
            update={"suggested_name": final_name, "status": "approved"}
        )
        candidates[target_idx] = updated_cand
        save_candidates_atomic(job_dir, candidates)

        matching_past_jobs_count = 0
        matching_past_jobs: list[dict[str, Any]] = []
        if not req.rename_only:
            try:
                preview = rematch_speaker_across_jobs(
                    workspace_dir=workspace_dir,
                    job_store=store,
                    speaker_store=resolved_speakers,
                    speaker_name=final_name,
                    dry_run=True,
                    exclude_job_id=job_id,
                )
                matching_past_jobs_count = int(preview["matched_jobs_count"])
                matching_past_jobs = list(preview["matches"])
            except Exception:  # noqa: BLE001
                matching_past_jobs_count = 0

        refreshed_doc = ensure_transcript_turns(
            TranscriptDocument.model_validate(
                json.loads(transcript_path.read_text(encoding="utf-8"))
            )
        )
        return {
            "candidate": updated_cand.model_dump(),
            "profile": profile_data,
            "transcript": refreshed_doc.model_dump(),
            "matching_past_jobs_count": matching_past_jobs_count,
            "matching_past_jobs": matching_past_jobs,
        }

    @router.post(
        "/jobs/{job_id}/candidates/{candidate_id}/reject",
        response_model=SpeakerCandidate,
    )
    def reject_job_candidate(job_id: str, candidate_id: str) -> SpeakerCandidate:
        """Mark a candidate profile suggestion as rejected."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")

        job_dir = workspace_dir / "jobs" / job_id
        candidates = load_candidates(job_dir)
        target_idx = next((i for i, c in enumerate(candidates) if c.candidate_id == candidate_id), -1)
        if target_idx < 0:
            raise HTTPException(status_code=404, detail=f"Aday profil bulunamadı: {candidate_id}")

        rejected = candidates[target_idx].model_copy(update={"status": "rejected"})
        candidates[target_idx] = rejected
        save_candidates_atomic(job_dir, candidates)
        return rejected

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
