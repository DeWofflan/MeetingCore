"""REST API routes for team member speaker voiceprint management."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from engine.audio.recorder import convert_to_16k_mono_wav, probe_wav_duration
from engine.audio.speaker_clips import (
    build_speaker_history,
    enroll_speaker_from_job,
    rematch_speaker_across_jobs,
)
from engine.audio.voiceprint import (
    DEFAULT_MATCH_THRESHOLD,
    SpeakerProfile,
    SpeakerProfileStore,
    extract_embedding,
)
from engine.queue.store import JobStore

ALLOWED_ENROLL_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}


class EnrollFromJobRequest(BaseModel):
    """Payload to create or reinforce a speaker profile from a processed meeting job."""

    job_id: str
    source_speaker: str
    target_name: str
    mode: Literal["create_or_reinforce"] = "create_or_reinforce"


class EnrollFromJobResponse(BaseModel):
    """Result of enrolling/reinforcing a speaker voiceprint from a job."""

    profile: SpeakerProfile
    renamed_in_job: bool
    clean_duration_sec: float


class RematchAllRequest(BaseModel):
    """Payload for zero-VRAM batch rematching of a speaker across past jobs."""

    dry_run: bool = False
    threshold: float = Field(default=DEFAULT_MATCH_THRESHOLD, ge=0.1, le=0.95)


def create_speakers_router(
    *,
    store: SpeakerProfileStore,
    embedding_fn: Callable[[Path], np.ndarray] | None = None,
    model_cache_dir: Path | None = None,
    job_store: JobStore | None = None,
    workspace_dir: Path | None = None,
) -> APIRouter:
    """Build the FastAPI router for speaker voiceprint enrollment, batch rematch, and history."""
    router = APIRouter(prefix="/api/speakers", tags=["speakers"])
    resolved_workspace = workspace_dir or store.voiceprints_dir.parent
    resolved_jobs = job_store or JobStore(db_path=resolved_workspace / "meetingcore.db")

    @router.get("", response_model=list[SpeakerProfile])
    def list_speakers() -> list[SpeakerProfile]:
        """List all registered speaker voiceprints."""
        return store.list_profiles()

    @router.post("/enroll", response_model=SpeakerProfile, status_code=201)
    def enroll_speaker(
        name: str = Form(...),
        file: UploadFile = File(...),
    ) -> SpeakerProfile:
        """Enroll a team member voiceprint from an uploaded audio sample (15-60s recommended)."""
        clean_name = name.strip()
        if not clean_name:
            raise HTTPException(status_code=400, detail="Konuşmacı adı boş olamaz.")

        original_name = (file.filename or "sample.wav").strip()
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_ENROLL_EXTENSIONS:
            allowed = ", ".join(sorted(ALLOWED_ENROLL_EXTENSIONS))
            raise HTTPException(
                status_code=400,
                detail=f"Desteklenmeyen ses formatı '{suffix}'. Desteklenenler: {allowed}",
            )

        with tempfile.TemporaryDirectory(prefix="mc_enroll_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            raw_path = tmp_path / f"raw{suffix}"
            normalized_path = tmp_path / "enroll_16k.wav"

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
            if duration_sec < 1.0:
                raise HTTPException(
                    status_code=400,
                    detail="Ses örneği çok kısa (en az 1 saniye, önerilen 15–60 saniye).",
                )

            try:
                if embedding_fn is not None:
                    vector = embedding_fn(normalized_path)
                else:
                    vector = extract_embedding(
                        normalized_path,
                        trim_silence=True,
                        model_cache_dir=model_cache_dir,
                    )
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Ses profili vektörü çıkarılamadı: {exc}",
                ) from exc

        return store.enroll_speaker(
            name=clean_name,
            embedding=vector,
            sample_duration_sec=duration_sec,
        )

    @router.post("/enroll-from-job", response_model=EnrollFromJobResponse)
    def enroll_from_job(payload: EnrollFromJobRequest) -> EnrollFromJobResponse:
        """Create or reinforce a speaker voiceprint from a meeting's clean utterances."""
        job = resolved_jobs.get_job(payload.job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {payload.job_id}")
        try:
            result = enroll_speaker_from_job(
                job=job,
                workspace_dir=resolved_workspace,
                speaker_store=store,
                source_speaker=payload.source_speaker,
                target_name=payload.target_name,
                embedding_fn=embedding_fn,
                model_cache_dir=model_cache_dir,
            )
            return EnrollFromJobResponse(**result)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Toplantıdan ses profili oluşturulamadı: {exc}",
            ) from exc

    @router.post("/{name}/rematch-all")
    def rematch_speaker_all(
        name: str,
        payload: RematchAllRequest | None = None,
    ) -> dict[str, Any]:
        """Scan past jobs' embeddings.npz on CPU to preview or apply speaker matches."""
        req = payload or RematchAllRequest()
        try:
            return rematch_speaker_across_jobs(
                workspace_dir=resolved_workspace,
                job_store=resolved_jobs,
                speaker_store=store,
                speaker_name=name,
                dry_run=req.dry_run,
                threshold=req.threshold,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Toplu geçmiş eşleştirme başarısız oldu: {exc}",
            ) from exc

    @router.get("/{name}/history")
    def get_speaker_history(name: str) -> dict[str, Any]:
        """Return cross-meeting speaking archive for a speaker across all existing jobs."""
        return build_speaker_history(
            workspace_dir=resolved_workspace,
            job_store=resolved_jobs,
            speaker_name=name,
        )

    @router.delete("/{speaker_id}")
    def delete_speaker(speaker_id: str) -> dict[str, str | bool]:
        """Remove a registered speaker voiceprint."""
        deleted = store.delete_profile(speaker_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Ses profili bulunamadı: {speaker_id}")
        return {"deleted": True, "id": speaker_id}

    return router
