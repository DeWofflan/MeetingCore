"""Unit, API, cancellation, VRAM-sequencing, and real-GPU tests for Phase 1B audio pipeline."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from engine.api.main import create_app
from engine.api.routes_speakers import create_speakers_router
from engine.audio.hardware import GpuInfo, HardwareProfile, HardwareProfiler
from engine.audio.pipeline_local import SequentialLocalAudioPipeline
from engine.audio.voiceprint import SpeakerProfileStore, cosine_similarity
from engine.queue.models import Job, JobStatus
from engine.queue.pipeline import CancellationToken, PipelineCancelledError


def _write_sine_wav(path: Path, duration_sec: float = 2.0, freq_hz: float = 440.0) -> None:
    """Create a deterministic 16kHz mono PCM-16 WAV file."""
    sr = 16000
    n_samples = int(sr * duration_sec)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    samples = (0.3 * np.sin(2.0 * math.pi * freq_hz * t) * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def _tier1_hardware_profiler() -> HardwareProfiler:
    class _MockTier1Profiler(HardwareProfiler):
        def profile(self) -> HardwareProfile:
            return HardwareProfiler.classify_gpu(
                gpu=GpuInfo(
                    detected=True,
                    name="NVIDIA GeForce RTX 3050 Laptop GPU",
                    total_vram_mb=4096,
                    free_vram_mb=3200,
                    driver_version="610.88",
                ),
                system_ram_total_mb=16384,
                system_ram_available_mb=8192,
            )

    return _MockTier1Profiler()


def test_speaker_profile_store_cosine_matching_and_unknown_clustering(tmp_path: Path) -> None:
    """Verify enrolled cosine matching, unknown speaker clustering, and deletion."""
    store = SpeakerProfileStore(voiceprints_dir=tmp_path / "voiceprints")

    vec_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    vec_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    vec_unk1 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    vec_unk1_similar = np.array([0.0, 0.0, 0.96, 0.28], dtype=np.float32)
    vec_unk2 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    prof_a = store.enroll_speaker("Ayşe", vec_a, sample_duration_sec=22.5)
    prof_b = store.enroll_speaker("Mehmet", vec_b, sample_duration_sec=18.0)

    assert len(store.list_profiles()) == 2
    assert (tmp_path / "voiceprints" / prof_a.embedding_file).exists()
    assert cosine_similarity(vec_a, vec_a) == pytest.approx(1.0, abs=1e-5)

    # Enrolled matches
    m_a = store.match_speaker(np.array([0.95, 0.05, 0.0, 0.0], dtype=np.float32), threshold=0.45)
    assert m_a.is_enrolled is True
    assert m_a.speaker == "Ayşe"
    assert m_a.speaker_id == prof_a.id
    assert m_a.confidence > 0.9

    m_b = store.match_speaker(np.array([0.05, 0.95, 0.0, 0.0], dtype=np.float32), threshold=0.45)
    assert m_b.is_enrolled is True
    assert m_b.speaker == "Mehmet"
    assert m_b.speaker_id == prof_b.id

    # Unknown speaker clustering
    store.reset_unknown_speakers()
    u1 = store.match_speaker(vec_unk1, threshold=0.45)
    assert u1.is_enrolled is False
    assert u1.speaker == "Konuşmacı 1"

    u1_again = store.match_speaker(vec_unk1_similar, threshold=0.45)
    assert u1_again.is_enrolled is False
    assert u1_again.speaker == "Konuşmacı 1"
    assert u1_again.confidence >= 0.45

    u2 = store.match_speaker(vec_unk2, threshold=0.45)
    assert u2.is_enrolled is False
    assert u2.speaker == "Konuşmacı 2"

    # Deletion cleans index and .npy
    assert store.delete_profile(prof_a.id) is True
    assert store.delete_profile(prof_a.id) is False
    assert not (tmp_path / "voiceprints" / prof_a.embedding_file).exists()
    assert [p.id for p in store.list_profiles()] == [prof_b.id]


def test_speakers_api_enroll_list_delete(tmp_path: Path) -> None:
    """Verify GET/POST/DELETE /api/speakers with FFmpeg normalization."""
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for speaker enrollment API test.")

    wav_path = tmp_path / "sample.wav"
    _write_sine_wav(wav_path, duration_sec=2.0)

    from fastapi import FastAPI

    store = SpeakerProfileStore(voiceprints_dir=tmp_path / "voiceprints")
    app = FastAPI()
    app.include_router(
        create_speakers_router(
            store=store,
            embedding_fn=lambda _p: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        )
    )

    with TestClient(app) as client:
        assert client.get("/api/speakers").json() == []

        with wav_path.open("rb") as fh:
            res = client.post(
                "/api/speakers/enroll",
                data={"name": "Deniz"},
                files={"file": ("deniz.wav", fh, "audio/wav")},
            )
        assert res.status_code == 201, res.text
        created = res.json()
        assert created["name"] == "Deniz"
        assert created["sample_count"] == 1
        assert created["sample_duration_sec"] >= 1.8

        listed = client.get("/api/speakers").json()
        assert len(listed) == 1
        assert listed[0]["id"] == created["id"]

        del_res = client.delete(f"/api/speakers/{created['id']}")
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True
        assert client.get("/api/speakers").json() == []


def test_sequential_pipeline_vram_cleanup_and_dual_track_merge(tmp_path: Path) -> None:
    """Verify strict Phase A -> VRAM clear -> Phase B -> VRAM clear order and transcript.json."""
    workspace = tmp_path / "ws"
    mic_wav = workspace / "recordings" / "job_dual" / "mic.wav"
    loop_wav = workspace / "recordings" / "job_dual" / "loopback.wav"
    _write_sine_wav(mic_wav, duration_sec=4.0, freq_hz=440.0)
    _write_sine_wav(loop_wav, duration_sec=4.0, freq_hz=660.0)

    store = SpeakerProfileStore(voiceprints_dir=workspace / "voiceprints")
    store.enroll_speaker("Ali", np.array([1.0, 0.0, 0.0], dtype=np.float32), 20.0)
    store.enroll_speaker("Zeynep", np.array([0.0, 1.0, 0.0], dtype=np.float32), 20.0)

    events: list[str] = []

    class _MockWhisper:
        def transcribe(self, path: str, **_kwargs: Any) -> tuple[list[Any], Any]:
            name = Path(path).name
            events.append(f"whisper_transcribe:{name}")
            if name == "mic.wav":
                segs = [
                    SimpleNamespace(start=0.5, end=1.8, text="Merhaba toplantıya başlayalım."),
                    SimpleNamespace(start=3.0, end=3.9, text="Tamamdır görevi aldım."),
                ]
            else:
                segs = [
                    SimpleNamespace(start=2.0, end=2.9, text="Gündem maddelerini paylaşıyorum."),
                ]
            return segs, SimpleNamespace(language="tr")

    class _MockExtractor:
        def load(self) -> None:
            events.append("ecapa_load")

        def extract(self, wav_path: Path | str, **_kwargs: Any) -> np.ndarray:
            events.append(f"ecapa_extract:{Path(wav_path).name}")
            if Path(wav_path).name == "mic.wav":
                return np.array([0.99, 0.01, 0.0], dtype=np.float32)
            return np.array([0.01, 0.99, 0.0], dtype=np.float32)

        def unload(self) -> None:
            events.append("ecapa_unload")

    def _whisper_factory(model_name: str, device: str, compute_type: str) -> Any:
        events.append(f"whisper_load:{model_name}:{device}:{compute_type}")
        return _MockWhisper()

    def _vram_clear() -> None:
        events.append("vram_clear")

    pipeline = SequentialLocalAudioPipeline(
        workspace_dir=workspace,
        speaker_store=store,
        hardware_profiler=_tier1_hardware_profiler(),
        whisper_factory=_whisper_factory,
        embedding_extractor_factory=_MockExtractor,
        vram_cleaner=_vram_clear,
        cuda_available_fn=lambda: True,
    )

    job = Job(
        id="job_dual",
        title="Çift Kanal Test",
        source_type="live_dual_track",
        status=JobStatus.PROCESSING_AUDIO,
        mic_path=str(mic_wav),
        loopback_path=str(loop_wav),
        duration_sec=4.0,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )

    progress_history: list[int] = []
    pipeline.process(job, CancellationToken(), progress_history.append)

    # Verify strict sequential VRAM lifecycle: Whisper -> vram_clear -> ECAPA -> vram_clear
    first_clear_idx = events.index("vram_clear")
    ecapa_load_idx = events.index("ecapa_load")
    ecapa_unload_idx = events.index("ecapa_unload")
    assert first_clear_idx < ecapa_load_idx, f"VRAM not cleared before ECAPA load: {events}"
    assert events.count("vram_clear") >= 2, f"Expected VRAM clear after both phases: {events}"
    assert events[-1] == "vram_clear"
    assert ecapa_unload_idx < len(events) - 1
    assert progress_history[-1] == 100

    # Verify transcript.json schema and chronological merge
    transcript_path = workspace / "jobs" / "job_dual" / "transcript.json"
    assert transcript_path.exists()
    data = json.loads(transcript_path.read_text(encoding="utf-8"))
    assert data["job_id"] == "job_dual"
    assert data["language"] == "tr"
    assert data["hardware_tier"] == "gpu_mid_sequential"
    assert len(data["segments"]) == 3

    # Chronological order: 0.5 (room_mic / Ali), 2.0 (remote_loopback / Zeynep), 3.0 (room_mic / Ali)
    assert [s["speaker"] for s in data["segments"]] == ["Ali", "Zeynep", "Ali"]
    assert [s["channel"] for s in data["segments"]] == [
        "room_mic",
        "remote_loopback",
        "room_mic",
    ]
    assert [s["timestamp_str"] for s in data["segments"]] == [
        "[00:00]",
        "[00:02]",
        "[00:03]",
    ]

    # Verify GET /api/jobs/{id}/transcript endpoint
    app = create_app(workspace_dir=workspace, start_worker=False)
    app.state.job_store.create_job(
        job_id="job_dual",
        title="Çift Kanal Test",
        source_type="live_dual_track",
        status=JobStatus.READY_FOR_AGENT,
    )
    with TestClient(app) as client:
        res = client.get("/api/jobs/job_dual/transcript")
        assert res.status_code == 200
        assert res.json()["job_id"] == "job_dual"
        assert len(res.json()["segments"]) == 3


def test_sequential_pipeline_cancellation_stops_and_cleans_vram(tmp_path: Path) -> None:
    """Cancellation mid-STT must stop immediately, clean VRAM, and skip Phase B."""
    workspace = tmp_path / "ws"
    wav_path = workspace / "recordings" / "job_cancel" / "audio_16k.wav"
    _write_sine_wav(wav_path, duration_sec=3.0)

    token = CancellationToken()
    events: list[str] = []

    class _CancellingWhisper:
        def transcribe(self, _path: str, **_kwargs: Any) -> tuple[Any, Any]:
            def _gen() -> Any:
                yield SimpleNamespace(start=0.0, end=1.0, text="İlk segment")
                token.cancel()
                yield SimpleNamespace(start=1.0, end=2.0, text="İkinci segment")

            return _gen(), SimpleNamespace(language="tr")

    class _ForbiddenExtractor:
        def load(self) -> None:
            events.append("ecapa_should_not_load")

    pipeline = SequentialLocalAudioPipeline(
        workspace_dir=workspace,
        hardware_profiler=_tier1_hardware_profiler(),
        whisper_factory=lambda *_args: _CancellingWhisper(),
        embedding_extractor_factory=_ForbiddenExtractor,
        vram_cleaner=lambda: events.append("vram_clear"),
        cuda_available_fn=lambda: True,
    )

    job = Job(
        id="job_cancel",
        title="Cancel Test",
        source_type="uploaded_file",
        status=JobStatus.PROCESSING_AUDIO,
        merged_path=str(wav_path),
        duration_sec=3.0,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )

    with pytest.raises(PipelineCancelledError):
        pipeline.process(job, token, lambda _p: None)

    assert "vram_clear" in events
    assert "ecapa_should_not_load" not in events
    assert not (workspace / "jobs" / "job_cancel" / "transcript.json").exists()


def _synthesize_speech_wav(target_wav: Path) -> bool:
    """Try synthesizing a short spoken clip via Windows SAPI so VAD+STT+ECAPA see real speech."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        return False
    raw_tts = target_wav.with_name("tts_raw.wav")
    ps_cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{raw_tts}'); "
        "$s.Speak('MeetingCore audio pipeline verification test one two three.'); "
        "$s.Dispose();"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0 or not raw_tts.exists() or raw_tts.stat().st_size <= 44:
        return False

    conv = subprocess.run(
        [
            ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_tts),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(target_wav),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return conv.returncode == 0 and target_wav.exists()


@pytest.mark.gpu
def test_real_cuda_sequential_pipeline_no_oom(tmp_path: Path) -> None:
    """Real hardware verification on 4 GB VRAM GPU: CUDA active and full sequential pipeline."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("faster_whisper")
    pytest.importorskip("speechbrain")

    assert torch.cuda.is_available() is True, "CUDA must be available on NVIDIA RTX 3050."

    project_root = Path(__file__).resolve().parents[2]
    shared_models = project_root / "workspace_data" / "models"
    workspace = tmp_path / "ws_gpu"
    audio_path = workspace / "recordings" / "job_gpu_real" / "audio_16k.wav"
    audio_path.parent.mkdir(parents=True, exist_ok=True)

    if not _synthesize_speech_wav(audio_path):
        _write_sine_wav(audio_path, duration_sec=3.0)

    pipeline = SequentialLocalAudioPipeline(
        workspace_dir=workspace,
        language="en",
        whisper_model_override="small",
    )
    # Reuse workspace_data/models cache so subsequent runs do not re-download checkpoints
    pipeline.models_dir = shared_models

    job = Job(
        id="job_gpu_real",
        title="GPU Sequential Smoke Test",
        source_type="uploaded_file",
        status=JobStatus.PROCESSING_AUDIO,
        merged_path=str(audio_path),
        duration_sec=3.0,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )

    progress_updates: list[int] = []
    pipeline.process(job, CancellationToken(), progress_updates.append)

    assert progress_updates[-1] == 100
    transcript_path = workspace / "jobs" / "job_gpu_real" / "transcript.json"
    assert transcript_path.exists()
    payload = json.loads(transcript_path.read_text(encoding="utf-8"))
    assert payload["job_id"] == "job_gpu_real"
    assert payload["model_used"] == "small"
    assert isinstance(payload["segments"], list)
    assert len(payload["segments"]) >= 1
    assert payload["segments"][0]["speaker"].startswith("Konuşmacı")
    assert payload["segments"][0]["timestamp_str"].startswith("[")
