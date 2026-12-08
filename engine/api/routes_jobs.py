"""REST API routes for audio devices, dual-track recording, uploads, and job queue."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel

from engine.audio.pipeline_local import TranscriptDocument

from engine.audio.recorder import (
    AudioDevicesResponse,
    DualTrackRecorder,
    RecorderStatus,
    convert_to_16k_mono_wav,
    list_audio_devices,
    probe_wav_duration,
)
from engine.queue.models import Job, JobStatus
from engine.queue.store import JobStore
from engine.queue.worker import JobWorker

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}


class RecorderStartRequest(BaseModel):
    """Payload for starting a live dual-track recording."""

    title: str | None = None
    mic_device_index: int | None = None
    loopback_device_index: int | None = None


class RecorderStopRequest(BaseModel):
    """Payload for stopping an active recording."""

    auto_enqueue: bool = True


class RecorderJobResponse(BaseModel):
    """Combined response containing both the job record and recorder state."""

    job: Job
    recorder: RecorderStatus


def create_jobs_router(
    *,
    store: JobStore,
    worker: JobWorker,
    recorder: DualTrackRecorder,
    recordings_root: Path,
    workspace_dir: Path | None = None,
) -> APIRouter:
    """Build the FastAPI router for audio devices, recording, upload, and jobs."""
    router = APIRouter(prefix="/api", tags=["jobs-and-audio"])
    resolved_workspace = workspace_dir or recordings_root.parent

    @router.get("/audio/devices", response_model=AudioDevicesResponse)
    def get_audio_devices() -> AudioDevicesResponse:
        """List available input microphones and WASAPI loopback output devices."""
        return list_audio_devices()

    @router.post("/jobs/upload", response_model=Job, status_code=201)
    def upload_audio_job(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
        auto_enqueue: bool = Form(default=True),
    ) -> Job:
        """Accept an external audio file, convert it to 16 kHz mono WAV, and queue a job."""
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

    @router.get("/jobs", response_model=list[Job])
    def list_jobs(status: JobStatus | None = Query(default=None)) -> list[Job]:
        """List all jobs (newest first), optionally filtered by status."""
        return store.list_jobs(status=status)

    @router.get("/jobs/{job_id}", response_model=Job)
    def get_job(job_id: str) -> Job:
        """Retrieve a single job by ID."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        return job

    @router.get("/jobs/{job_id}/transcript", response_model=TranscriptDocument)
    def get_job_transcript(job_id: str) -> TranscriptDocument:
        """Return the generated transcript.json for a processed job."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        transcript_path = resolved_workspace / "jobs" / job_id / "transcript.json"
        if not transcript_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Bu iş için henüz transkript üretilmedi: {job_id}",
            )
        try:
            raw = json.loads(transcript_path.read_text(encoding="utf-8"))
            return TranscriptDocument.model_validate(raw)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Transkript dosyası okunamadı: {exc}",
            ) from exc

    @router.post("/jobs/{job_id}/enqueue", response_model=Job)
    def enqueue_job(job_id: str) -> Job:
        """Transition a paused/failed/cancelled job into QUEUED for processing."""
        try:
            updated = worker.enqueue_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        return updated

    @router.post("/jobs/{job_id}/cancel", response_model=Job)
    def cancel_job(job_id: str) -> Job:
        """Safely cancel a queued or actively processing job without deleting raw audio."""
        updated = worker.cancel_job(job_id)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        return updated

    @router.delete("/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, str | bool]:
        """Delete a job entry from SQLite (raw audio files remain preserved on disk)."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        if job.status in {JobStatus.RECORDING, JobStatus.PROCESSING_AUDIO}:
            raise HTTPException(
                status_code=409,
                detail="Aktif kayıt veya işleme devam ederken iş silinemez. Önce durdurun.",
            )
        deleted = store.delete_job(job_id)
        return {"deleted": deleted, "id": job_id}

    @router.post("/recorder/start", response_model=RecorderJobResponse)
    def recorder_start(payload: RecorderStartRequest | None = None) -> RecorderJobResponse:
        """Start dual-track (mic + WASAPI loopback) chunked recording."""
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

    @router.post("/recorder/pause", response_model=RecorderStatus)
    def recorder_pause() -> RecorderStatus:
        """Pause the active dual-track recording."""
        try:
            return recorder.pause()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/recorder/resume", response_model=RecorderStatus)
    def recorder_resume() -> RecorderStatus:
        """Resume a paused dual-track recording."""
        try:
            return recorder.resume()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/recorder/stop", response_model=RecorderJobResponse)
    def recorder_stop(payload: RecorderStopRequest | None = None) -> RecorderJobResponse:
        """Stop recording, merge chunks with FFmpeg, and optionally enqueue the job."""
        req = payload or RecorderStopRequest()
        try:
            job = recorder.stop(auto_enqueue=req.auto_enqueue)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return RecorderJobResponse(job=job, recorder=recorder.status())

    @router.get("/recorder/status", response_model=RecorderStatus)
    def recorder_status() -> RecorderStatus:
        """Return live status of the dual-track recorder."""
        return recorder.status()

    return router
