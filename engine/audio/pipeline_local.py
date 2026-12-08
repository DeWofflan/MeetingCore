"""Sequential 4 GB VRAM-safe local audio pipeline (Silero VAD + faster-whisper + ECAPA-TDNN)."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from engine.audio.hardware import HardwareProfile, HardwareProfiler
from engine.audio.recorder import probe_wav_duration
from engine.audio.voiceprint import (
    DEFAULT_MATCH_THRESHOLD,
    ECAPAEmbeddingExtractor,
    SpeakerProfileStore,
    UnknownSpeakerCluster,
    is_audio_silent,
    load_wav_mono_16k,
)
from engine.audio.vram import release_vram
from engine.queue.models import Job
from engine.queue.pipeline import AudioPipeline, CancellationToken


class TranscriptSegment(BaseModel):
    """Single diarized and speaker-matched transcript segment."""

    start: float
    end: float
    timestamp_str: str
    speaker: str
    confidence: float
    channel: str
    text: str


class TranscriptDocument(BaseModel):
    """Standard transcript.json output schema for downstream analysis."""

    job_id: str
    language: str
    duration_sec: float
    hardware_tier: str
    model_used: str
    segments: list[TranscriptSegment] = Field(default_factory=list)


@dataclass
class _RawSegment:
    start: float
    end: float
    text: str
    channel: str
    wav_path: Path


def format_timestamp(seconds: float) -> str:
    """Format seconds as [MM:SS] (or [HH:MM:SS] if >= 1 hour)."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


def _register_windows_cuda_dll_dirs() -> None:
    """Ensure PyTorch/NVIDIA CUDA DLL folders are discoverable by ctranslate2 on Windows."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    try:
        import torch  # noqa: PLC0415

        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            os.add_dll_directory(str(torch_lib))
            os.environ["PATH"] = f"{torch_lib}{os.pathsep}{os.environ.get('PATH', '')}"
    except Exception:  # noqa: BLE001
        pass


def _torch_cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _default_whisper_factory(
    model_name: str,
    device: str,
    compute_type: str,
    download_root: Path,
) -> Any:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    _register_windows_cuda_dll_dirs()
    from faster_whisper import WhisperModel  # noqa: PLC0415

    download_root.mkdir(parents=True, exist_ok=True)
    return WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        download_root=str(download_root),
    )


class SequentialLocalAudioPipeline(AudioPipeline):
    """Deterministic sequential audio pipeline designed for 4 GB VRAM GPUs.

    Enforces strict single-model GPU residency:
      Phase A: Silero VAD (CPU/ONNX) + faster-whisper (GPU int8) -> full VRAM release
      Phase B: ECAPA-TDNN voiceprint extraction & cosine matching -> full VRAM release
    """

    def __init__(
        self,
        *,
        workspace_dir: Path | None = None,
        speaker_store: SpeakerProfileStore | None = None,
        hardware_profiler: HardwareProfiler | None = None,
        language: str = "tr",
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        whisper_model_override: str | None = None,
        whisper_factory: Callable[[str, str, str], Any] | None = None,
        embedding_extractor_factory: Callable[[], Any] | None = None,
        vram_cleaner: Callable[[], None] | None = None,
        cuda_available_fn: Callable[[], bool] | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parents[2]
        self.workspace_dir = (
            Path(workspace_dir) if workspace_dir else (project_root / "workspace_data")
        )
        self.models_dir = self.workspace_dir / "models"
        self.speaker_store = speaker_store or SpeakerProfileStore(
            voiceprints_dir=self.workspace_dir / "voiceprints"
        )
        self.hardware_profiler = hardware_profiler or HardwareProfiler()
        self.language = language
        self.match_threshold = match_threshold
        self.whisper_model_override = whisper_model_override
        self._whisper_factory = whisper_factory
        self._embedding_extractor_factory = embedding_extractor_factory
        self._vram_cleaner = vram_cleaner or release_vram
        self._cuda_available_fn = cuda_available_fn or _torch_cuda_available

    def _resolve_tracks(self, job: Job) -> list[tuple[str, Path]]:
        """Select active audio tracks for dual-track recordings or uploaded files."""
        tracks: list[tuple[str, Path]] = []

        if job.source_type == "live_dual_track":
            if job.mic_path:
                mic_p = Path(job.mic_path)
                if mic_p.exists() and not is_audio_silent(mic_p):
                    tracks.append(("room_mic", mic_p))
            if job.loopback_path:
                loop_p = Path(job.loopback_path)
                if loop_p.exists() and not is_audio_silent(loop_p):
                    tracks.append(("remote_loopback", loop_p))
            if not tracks and job.merged_path:
                merged_p = Path(job.merged_path)
                if merged_p.exists():
                    tracks.append(("mixed", merged_p))
        else:
            if job.merged_path:
                merged_p = Path(job.merged_path)
                if merged_p.exists():
                    tracks.append(("mixed", merged_p))
            elif job.mic_path:
                mic_p = Path(job.mic_path)
                if mic_p.exists():
                    tracks.append(("room_mic", mic_p))

        if not tracks:
            raise FileNotFoundError(
                f"İş '{job.id}' için işlenecek geçerli bir ses dosyası bulunamadı."
            )
        return tracks

    def _select_whisper_config(self, hardware: HardwareProfile) -> tuple[str, str, str]:
        """Select (model_name, device, compute_type) from HardwareProfile and CUDA state."""
        cuda_ok = self._cuda_available_fn()

        if hardware.tier_level == 0 or not cuda_ok:
            model_name = self.whisper_model_override or "small"
            return model_name, "cpu", "int8"

        if hardware.tier_level == 1:
            model_name = self.whisper_model_override or hardware.recommended_whisper
            return model_name, "cuda", "int8"

        model_name = self.whisper_model_override or hardware.recommended_whisper
        return model_name, "cuda", hardware.compute_type

    def _create_whisper_model(
        self,
        model_name: str,
        device: str,
        compute_type: str,
    ) -> Any:
        if self._whisper_factory is not None:
            return self._whisper_factory(model_name, device, compute_type)
        return _default_whisper_factory(
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            download_root=self.models_dir / "whisper",
        )

    def _create_embedding_extractor(self) -> Any:
        if self._embedding_extractor_factory is not None:
            return self._embedding_extractor_factory()
        return ECAPAEmbeddingExtractor(
            model_cache_dir=self.models_dir / "ecapa_tdnn",
        )

    def _clear_vram(self) -> None:
        self._vram_cleaner()

    def transcript_path_for(self, job_id: str) -> Path:
        """Return the canonical transcript.json output path for a job."""
        return self.workspace_dir / "jobs" / job_id / "transcript.json"

    def process(
        self,
        job: Job,
        cancel_token: CancellationToken,
        on_progress: Callable[[int], None],
    ) -> None:
        """Execute sequential VAD+STT -> VRAM clear -> Voiceprint matching -> transcript.json."""
        cancel_token.check()
        on_progress(5)

        tracks = self._resolve_tracks(job)
        durations = [probe_wav_duration(path) for _, path in tracks]
        duration_sec = max(durations) if durations else float(job.duration_sec or 0.0)
        if duration_sec <= 0.0:
            duration_sec = float(job.duration_sec or 1.0)

        hardware = self.hardware_profiler.profile()
        model_name, device, compute_type = self._select_whisper_config(hardware)

        cancel_token.check()
        on_progress(10)

        # ------------------------------------------------------------------
        # Phase A: Silero VAD (CPU/ONNX) + faster-whisper STT (GPU int8)
        # ------------------------------------------------------------------
        raw_segments: list[_RawSegment] = []
        detected_language = self.language
        whisper_model: Any = None

        try:
            whisper_model = self._create_whisper_model(model_name, device, compute_type)
            total_tracks = len(tracks)

            for track_idx, (channel, wav_path) in enumerate(tracks):
                cancel_token.check()
                # Pass decoded 16kHz float32 waveform to real faster-whisper to avoid PyAV version quirks
                if self._whisper_factory is None:
                    audio_input: Any = load_wav_mono_16k(wav_path)[0]
                else:
                    audio_input = str(wav_path)
                segments_iter, info = whisper_model.transcribe(
                    audio_input,
                    language=self.language,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                )
                if info is not None and getattr(info, "language", None):
                    detected_language = str(info.language)

                track_base = 15.0 + (45.0 * track_idx / total_tracks)
                track_span = 45.0 / total_tracks

                for seg in segments_iter:
                    cancel_token.check()
                    text = str(getattr(seg, "text", "")).strip()
                    if not text:
                        continue
                    start = max(0.0, float(getattr(seg, "start", 0.0)))
                    end = max(start, float(getattr(seg, "end", start)))
                    raw_segments.append(
                        _RawSegment(
                            start=start,
                            end=end,
                            text=text,
                            channel=channel,
                            wav_path=wav_path,
                        )
                    )
                    ratio = min(1.0, end / max(duration_sec, 0.1))
                    on_progress(min(60, int(track_base + ratio * track_span)))
        finally:
            del whisper_model
            self._clear_vram()

        cancel_token.check()
        on_progress(65)

        # ------------------------------------------------------------------
        # Phase B: ECAPA-TDNN Voiceprint Extraction & Speaker Matching
        # ------------------------------------------------------------------
        final_segments: list[TranscriptSegment] = []

        if raw_segments:
            enrolled_cache = self.speaker_store.load_embeddings()
            unknown_clusters: list[UnknownSpeakerCluster] = []
            extractor: Any = None

            try:
                extractor = self._create_embedding_extractor()
                if hasattr(extractor, "load"):
                    extractor.load()

                total_segs = len(raw_segments)
                for idx, raw_seg in enumerate(raw_segments):
                    cancel_token.check()
                    try:
                        # Extract voiceprint from raw 16kHz audio slice (no noise-suppression distortion)
                        embedding = extractor.extract(
                            raw_seg.wav_path,
                            start_sec=raw_seg.start,
                            end_sec=raw_seg.end,
                            trim_silence=False,
                        )
                        match = self.speaker_store.match_speaker(
                            embedding,
                            threshold=self.match_threshold,
                            unknown_clusters=unknown_clusters,
                            enrolled_cache=enrolled_cache,
                        )
                        speaker_label = match.speaker
                        confidence = match.confidence
                    except Exception:  # noqa: BLE001
                        speaker_label = "Konuşmacı 1"
                        confidence = 0.0

                    final_segments.append(
                        TranscriptSegment(
                            start=round(raw_seg.start, 2),
                            end=round(raw_seg.end, 2),
                            timestamp_str=format_timestamp(raw_seg.start),
                            speaker=speaker_label,
                            confidence=round(float(confidence), 4),
                            channel=raw_seg.channel,
                            text=raw_seg.text,
                        )
                    )
                    progress_val = 65 + int(((idx + 1) / total_segs) * 30)
                    on_progress(min(95, progress_val))
            finally:
                if extractor is not None and hasattr(extractor, "unload"):
                    extractor.unload()
                del extractor
                self._clear_vram()

        cancel_token.check()

        # Merge dual-track segments chronologically
        final_segments.sort(key=lambda item: (item.start, item.end))

        transcript = TranscriptDocument(
            job_id=job.id,
            language=detected_language,
            duration_sec=round(duration_sec, 2),
            hardware_tier=hardware.tier_id,
            model_used=model_name,
            segments=final_segments,
        )

        out_path = self.transcript_path_for(job.id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(transcript.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(out_path)

        on_progress(100)
