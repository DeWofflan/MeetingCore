"""REST API routes for team member speaker voiceprint management."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from engine.audio.recorder import convert_to_16k_mono_wav, probe_wav_duration
from engine.audio.voiceprint import (
    SpeakerProfile,
    SpeakerProfileStore,
    extract_embedding,
)

ALLOWED_ENROLL_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}


def create_speakers_router(
    *,
    store: SpeakerProfileStore,
    embedding_fn: Callable[[Path], np.ndarray] | None = None,
    model_cache_dir: Path | None = None,
) -> APIRouter:
    """Build the FastAPI router for speaker voiceprint enrollment and management."""
    router = APIRouter(prefix="/api/speakers", tags=["speakers"])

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

    @router.delete("/{speaker_id}")
    def delete_speaker(speaker_id: str) -> dict[str, str | bool]:
        """Remove a registered speaker voiceprint."""
        deleted = store.delete_profile(speaker_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Ses profili bulunamadı: {speaker_id}")
        return {"deleted": True, "id": speaker_id}

    return router
