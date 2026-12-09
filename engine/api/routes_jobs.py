"""REST API routes for audio devices, dual-track recording, uploads, and job queue."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from engine.audio.pipeline_local import (
    TranscriptDocument,
    ensure_transcript_turns,
    rematch_job_transcript,
    rename_speaker_in_transcript,
    save_transcript_atomic,
)
from engine.audio.speaker_clips import build_speaker_clip, safe_speaker_slug
from engine.audio.voiceprint import SpeakerProfileStore, load_wav_mono_16k

from engine.audio.process_loopback import (
    AudioApplicationsResponse,
    list_audio_applications,
)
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
    target_process_id: int | None = None
    target_process_name: str | None = None


class RecorderStopRequest(BaseModel):
    """Payload for stopping an active recording."""

    auto_enqueue: bool = True


class RecorderJobResponse(BaseModel):
    """Combined response containing both the job record and recorder state."""

    job: Job
    recorder: RecorderStatus


class RenameSpeakerRequest(BaseModel):
    """Payload for atomically renaming a speaker label across a job's transcript."""

    old_name: str
    new_name: str


class WaveformResponse(BaseModel):
    """Normalized RMS amplitude peaks for editorial waveform visualization."""

    job_id: str
    duration_sec: float
    peaks: list[float]


def create_jobs_router(
    *,
    store: JobStore,
    worker: JobWorker,
    recorder: DualTrackRecorder,
    recordings_root: Path,
    workspace_dir: Path | None = None,
    speaker_store: SpeakerProfileStore | None = None,
) -> APIRouter:
    """Build the FastAPI router for audio devices, recording, upload, and jobs."""
    router = APIRouter(prefix="/api", tags=["jobs-and-audio"])
    resolved_workspace = workspace_dir or recordings_root.parent
    resolved_speakers = speaker_store or SpeakerProfileStore(
        voiceprints_dir=resolved_workspace / "voiceprints"
    )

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
            doc = TranscriptDocument.model_validate(raw)
            return ensure_transcript_turns(doc)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Transkript dosyası okunamadı: {exc}",
            ) from exc

    @router.patch("/jobs/{job_id}/speakers", response_model=TranscriptDocument)
    def rename_job_speaker(
        job_id: str,
        payload: RenameSpeakerRequest,
    ) -> TranscriptDocument:
        """Atomically rename a speaker across all segments and turns in transcript.json."""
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
            doc = TranscriptDocument.model_validate(raw)
            updated = rename_speaker_in_transcript(
                doc,
                old_name=payload.old_name,
                new_name=payload.new_name,
            )
            save_transcript_atomic(transcript_path, updated)
            return updated
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Konuşmacı adı güncellenemedi: {exc}",
            ) from exc

    def _resolve_playable_audio(job: Job) -> Path:
        for candidate in (job.merged_path, job.mic_path, job.loopback_path):
            if candidate:
                p = Path(candidate)
                if p.is_file():
                    return p
        raise HTTPException(
            status_code=404,
            detail=f"Bu iş için oynatılabilir ses dosyası bulunamadı: {job.id}",
        )

    @router.get("/jobs/{job_id}/speakers/{speaker_name}/audio")
    def get_job_speaker_audio(job_id: str, speaker_name: str) -> FileResponse:
        """Build (or serve cached) clean non-overlapping audio clip for a single speaker."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        try:
            clip_path, _dur = build_speaker_clip(
                job=job,
                workspace_dir=resolved_workspace,
                speaker_name=speaker_name,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Konuşmacı ses kesiti üretilemedi: {exc}",
            ) from exc
        slug = safe_speaker_slug(speaker_name)
        return FileResponse(
            path=clip_path,
            media_type="audio/wav",
            filename=f"{job_id}_{slug}.wav",
        )

    @router.get("/jobs/{job_id}/audio")
    def get_job_audio(job_id: str) -> FileResponse:
        """Stream the job's recorded or uploaded WAV audio with Range-seek support."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        audio_path = _resolve_playable_audio(job)
        return FileResponse(
            path=audio_path,
            media_type="audio/wav",
            filename=f"{job_id}.wav",
        )

    @router.get("/jobs/{job_id}/waveform", response_model=WaveformResponse)
    def get_job_waveform(
        job_id: str,
        buckets: int = Query(default=140, ge=24, le=400),
    ) -> WaveformResponse:
        """Compute normalized RMS amplitude bars for the audio waveform timeline."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        audio_path = _resolve_playable_audio(job)
        try:
            audio, sr = load_wav_mono_16k(audio_path)
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Ses dalga formu okunamadı: {exc}",
            ) from exc

        duration_sec = round(float(audio.size) / float(max(sr, 1)), 2) if audio.size else float(job.duration_sec or 0.0)
        if audio.size == 0:
            return WaveformResponse(job_id=job_id, duration_sec=duration_sec, peaks=[0.08] * buckets)

        edges = np.linspace(0, audio.size, buckets + 1, dtype=np.int64)
        rms_vals: list[float] = []
        for i in range(buckets):
            start_i = int(edges[i])
            end_i = max(start_i + 1, int(edges[i + 1]))
            chunk = audio[start_i:end_i]
            rms = float(np.sqrt(np.mean(chunk * chunk))) if chunk.size else 0.0
            rms_vals.append(rms)

        peak_max = max(rms_vals) if rms_vals else 0.0
        if peak_max > 1e-6:
            # Mild power curve (0.7) keeps quiet speech visually legible alongside loud peaks
            normalized = [
                round(max(0.06, min(1.0, (val / peak_max) ** 0.7)), 3)
                for val in rms_vals
            ]
        else:
            normalized = [0.08] * buckets

        return WaveformResponse(
            job_id=job_id,
            duration_sec=duration_sec,
            peaks=normalized,
        )

    @router.post("/jobs/{job_id}/rematch", response_model=TranscriptDocument)
    def rematch_job_speakers(job_id: str) -> TranscriptDocument:
        """Zero-cost CPU rematch of saved cluster centroids against current SpeakerProfileStore."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        job_dir = resolved_workspace / "jobs" / job_id
        try:
            return rematch_job_transcript(job_dir, resolved_speakers)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Yeniden eşleştirme başarısız oldu: {exc}",
            ) from exc

    @router.post("/jobs/{job_id}/reprocess", response_model=Job)
    def reprocess_job(job_id: str) -> Job:
        """Re-queue an existing job for full STT + voiceprint reprocessing from raw audio."""
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        _resolve_playable_audio(job)
        try:
            updated = worker.enqueue_job(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"İş bulunamadı: {job_id}")
        return updated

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

    @router.get("/recorder/audio-apps", response_model=AudioApplicationsResponse)
    def get_recorder_audio_apps() -> AudioApplicationsResponse:
        """List running communication/browser apps eligible for isolated Process Loopback."""
        return list_audio_applications()

    @router.post("/recorder/start", response_model=RecorderJobResponse)
    def recorder_start(payload: RecorderStartRequest | None = None) -> RecorderJobResponse:
        """Start dual-track (mic + Process/WASAPI loopback) chunked recording."""
        req = payload or RecorderStartRequest()
        try:
            job, rec_status = recorder.start(
                title=req.title,
                mic_device_index=req.mic_device_index,
                loopback_device_index=req.loopback_device_index,
                target_process_id=req.target_process_id,
                target_process_name=req.target_process_name,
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
