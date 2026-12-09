"""Phase 5 tests: hybrid cloud/local STT, cluster cleanup, turn grouping, speaker rename, and contextual repair."""

from __future__ import annotations

import json
import math
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from engine.analysis.byok_runner import ByokRunner
from engine.api.main import create_app
from engine.audio.hardware import GpuInfo, HardwareProfile, HardwareProfiler
from engine.audio.pipeline_local import (
    SequentialLocalAudioPipeline,
    TranscriptDocument,
    TranscriptSegment,
    _RawSegment,
    deduplicate_raw_segments,
    group_segments_into_turns,
)
from engine.audio.stt_remote import (
    RemoteSttClient,
    RuntimeSecretsStore,
    SttConfigStore,
    SttSettings,
)
from engine.audio.voiceprint import (
    SpeakerProfileStore,
    UnknownSpeakerCluster,
    merge_unknown_clusters,
)
from engine.mcp.server import MeetingCoreMcpService
from engine.queue.models import Job, JobStatus
from engine.queue.pipeline import CancellationToken


def _write_sine_wav(path: Path, duration_sec: float = 6.0, freq_hz: float = 440.0) -> None:
    sr = 16000
    n_samples = int(sr * duration_sec)
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    samples = (0.28 * np.sin(2.0 * math.pi * freq_hz * t) * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def _mock_tier1_profiler() -> HardwareProfiler:
    class _Profiler(HardwareProfiler):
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

    return _Profiler()


def test_remote_stt_groq_vocabulary_ecapa_and_local_fallback(tmp_path: Path) -> None:
    """Verify remote_api Groq verbose_json + vocabulary_prompt + local ECAPA + local fallback on failure."""
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for MP3 compression in remote STT test.")

    workspace = tmp_path / "ws"
    wav_path = workspace / "recordings" / "job_remote" / "audio_16k.wav"
    _write_sine_wav(wav_path, duration_sec=6.0)

    stt_store = SttConfigStore(workspace)
    stt_store.save(
        SttSettings(
            mode="remote_api",
            provider="groq",
            model="whisper-large-v3-turbo",
            vocabulary_prompt="MeetingCore, FastAPI, Deniz",
            fallback_to_local=True,
        )
    )

    secrets_store = RuntimeSecretsStore()
    secrets_store.set_stt_key("groq", "gsk_test_secret_12345")

    # Verify API key is NEVER written to config.json
    cfg_raw = (workspace / "config.json").read_text(encoding="utf-8")
    assert "gsk_test_secret_12345" not in cfg_raw

    speaker_store = SpeakerProfileStore(voiceprints_dir=workspace / "voiceprints")
    speaker_store.enroll_speaker("Deniz", np.array([1.0, 0.0, 0.0], dtype=np.float32), 20.0)

    captured_requests: list[dict[str, Any]] = []

    def _groq_ok_handler(request: httpx.Request) -> httpx.Response:
        body_text = request.read().decode("utf-8", errors="ignore")
        captured_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": body_text,
            }
        )
        return httpx.Response(
            200,
            json={
                "language": "tr",
                "segments": [
                    {"start": 0.0, "end": 2.4, "text": "MeetingCore sürümünü konuşuyoruz."},
                    {"start": 2.8, "end": 5.2, "text": "FastAPI katmanı hazır."},
                ],
            },
        )

    class _MockExtractor:
        def load(self) -> None:
            pass

        def extract(self, _wav_path: Path | str, **_kwargs: Any) -> np.ndarray:
            return np.array([0.98, 0.02, 0.0], dtype=np.float32)

        def unload(self) -> None:
            pass

    mock_http = httpx.Client(transport=httpx.MockTransport(_groq_ok_handler))
    pipeline = SequentialLocalAudioPipeline(
        workspace_dir=workspace,
        speaker_store=speaker_store,
        hardware_profiler=_mock_tier1_profiler(),
        embedding_extractor_factory=_MockExtractor,
        vram_cleaner=lambda: None,
        secrets_store=secrets_store,
        stt_config_store=stt_store,
        remote_stt_client=RemoteSttClient(http_client=mock_http),
    )

    job = Job(
        id="job_remote",
        title="Groq Hybrid Test",
        source_type="uploaded_file",
        status=JobStatus.PROCESSING_AUDIO,
        merged_path=str(wav_path),
        duration_sec=6.0,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )

    pipeline.process(job, CancellationToken(), lambda _p: None)
    mock_http.close()

    assert len(captured_requests) == 1
    assert "api.groq.com/openai/v1/audio/transcriptions" in captured_requests[0]["url"]
    assert captured_requests[0]["auth"] == "Bearer gsk_test_secret_12345"
    assert "MeetingCore, FastAPI, Deniz" in captured_requests[0]["body"]
    assert "verbose_json" in captured_requests[0]["body"]

    doc = TranscriptDocument.model_validate(
        json.loads((workspace / "jobs" / "job_remote" / "transcript.json").read_text(encoding="utf-8"))
    )
    assert doc.stt_mode == "remote_api"
    assert doc.stt_provider == "groq"
    assert doc.stt_fallback_used is False
    assert len(doc.segments) == 2
    assert all(s.speaker == "Deniz" for s in doc.segments)
    # Same speaker with 0.4s gap (<= 2.5s) should be grouped into 1 fluent turn
    assert len(doc.turns) == 1
    assert doc.turns[0].speaker == "Deniz"
    assert "MeetingCore" in doc.turns[0].text and "FastAPI" in doc.turns[0].text

    # --- Now test automatic fallback to local faster-whisper on HTTP 429 / network error ---
    def _groq_fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})

    captured_whisper_kwargs: dict[str, Any] = {}

    class _FallbackWhisper:
        def transcribe(self, _audio: Any, **kwargs: Any) -> tuple[list[Any], Any]:
            captured_whisper_kwargs.update(kwargs)
            return [
                SimpleNamespace(start=0.0, end=2.5, text="Yerel yedek motordan döküm."),
            ], SimpleNamespace(language="tr")

    fail_http = httpx.Client(transport=httpx.MockTransport(_groq_fail_handler))
    fallback_pipeline = SequentialLocalAudioPipeline(
        workspace_dir=workspace,
        speaker_store=speaker_store,
        hardware_profiler=_mock_tier1_profiler(),
        whisper_factory=lambda *_args: _FallbackWhisper(),
        embedding_extractor_factory=_MockExtractor,
        vram_cleaner=lambda: None,
        cuda_available_fn=lambda: True,
        secrets_store=secrets_store,
        stt_config_store=stt_store,
        remote_stt_client=RemoteSttClient(http_client=fail_http),
    )

    job_fb = job.model_copy(update={"id": "job_fallback"})
    fallback_pipeline.process(job_fb, CancellationToken(), lambda _p: None)
    fail_http.close()

    fb_doc = TranscriptDocument.model_validate(
        json.loads((workspace / "jobs" / "job_fallback" / "transcript.json").read_text(encoding="utf-8"))
    )
    assert fb_doc.stt_mode == "local"
    assert fb_doc.stt_fallback_used is True
    assert fb_doc.stt_fallback_reason is not None
    assert captured_whisper_kwargs.get("condition_on_previous_text") is False
    assert (
        captured_whisper_kwargs.get("initial_prompt")
        == "Toplantı terimleri ve isimler: MeetingCore, FastAPI, Deniz"
    )
    assert fb_doc.segments[0].text == "Yerel yedek motordan döküm."


def test_short_segment_no_new_cluster_post_merge_dedup_and_turns(tmp_path: Path) -> None:
    """Verify <1.8s segments never open new clusters, post-merge >=0.55 works, dedup and turn grouping work."""
    # 1) Deduplication of consecutive identical/near-identical Whisper hallucinations
    wav = tmp_path / "sample.wav"
    raw = [
        _RawSegment(0.0, 2.5, "Toplantıya başlıyoruz.", "mixed", wav),
        _RawSegment(2.5, 4.0, "Toplantıya başlıyoruz!", "mixed", wav),
        _RawSegment(4.1, 6.0, "evet evet evet evet", "mixed", wav),
        _RawSegment(6.2, 8.5, "Bütçe onaylandı.", "mixed", wav),
    ]
    deduped = deduplicate_raw_segments(raw)
    assert len(deduped) == 3
    assert deduped[0].text == "Toplantıya başlıyoruz."
    assert deduped[1].text == "evet"
    assert deduped[2].text == "Bütçe onaylandı."

    # 2) Post-recording cluster merge (>= 0.55 cosine similarity) + label normalization
    clusters = [
        UnknownSpeakerCluster("Konuşmacı 1", np.array([1.0, 0.0, 0.0], dtype=np.float32), count=2),
        UnknownSpeakerCluster("Konuşmacı 2", np.array([0.0, 1.0, 0.0], dtype=np.float32), count=2),
        # Cosine similarity with Konuşmacı 1 is ~0.707 (>= 0.55) -> merges into Konuşmacı 1
        UnknownSpeakerCluster("Konuşmacı 3", np.array([0.75, 0.0, 0.66], dtype=np.float32), count=1),
    ]
    label_map = merge_unknown_clusters(clusters, merge_threshold=0.55)
    assert label_map["Konuşmacı 1"] == "Konuşmacı 1"
    assert label_map["Konuşmacı 3"] == "Konuşmacı 1"
    assert label_map["Konuşmacı 2"] == "Konuşmacı 2"

    # 3) Full pipeline check: short (<1.8s) unmatched segment inherits neighbor instead of creating Konuşmacı 2
    workspace = tmp_path / "ws_cluster"
    _write_sine_wav(workspace / "recordings" / "job_c" / "audio_16k.wav", duration_sec=8.0)

    class _ClusterWhisper:
        def transcribe(self, _path: str, **_kwargs: Any) -> tuple[list[Any], Any]:
            return [
                SimpleNamespace(start=0.0, end=2.5, text="İlk uzun konuşma bloğu."),
                SimpleNamespace(start=2.8, end=3.6, text="Hı hı."),  # 0.8s < 1.8s
                SimpleNamespace(start=4.0, end=6.5, text="Devam eden aynı konuşmacı."),
            ], SimpleNamespace(language="tr")

    class _NoisyShortExtractor:
        def load(self) -> None:
            pass

        def extract(self, _wav: Path | str, start_sec: float = 0.0, **_kwargs: Any) -> np.ndarray:
            if start_sec < 1.0:
                return np.array([1.0, 0.0, 0.0], dtype=np.float32)
            if start_sec < 3.5:
                # Orthogonal noisy embedding for short 0.8s segment
                return np.array([0.0, 1.0, 0.0], dtype=np.float32)
            return np.array([0.95, 0.05, 0.0], dtype=np.float32)

        def unload(self) -> None:
            pass

    pipeline = SequentialLocalAudioPipeline(
        workspace_dir=workspace,
        hardware_profiler=_mock_tier1_profiler(),
        whisper_factory=lambda *_args: _ClusterWhisper(),
        embedding_extractor_factory=_NoisyShortExtractor,
        vram_cleaner=lambda: None,
        cuda_available_fn=lambda: True,
    )
    job = Job(
        id="job_c",
        title="Cluster Test",
        source_type="uploaded_file",
        status=JobStatus.PROCESSING_AUDIO,
        merged_path=str(workspace / "recordings" / "job_c" / "audio_16k.wav"),
        duration_sec=8.0,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    pipeline.process(job, CancellationToken(), lambda _p: None)

    doc = TranscriptDocument.model_validate(
        json.loads((workspace / "jobs" / "job_c" / "transcript.json").read_text(encoding="utf-8"))
    )
    # Short segment must NOT have opened Konuşmacı 2
    assert {s.speaker for s in doc.segments} == {"Konuşmacı 1"}
    # All 3 consecutive segments by Konuşmacı 1 with <= 2.5s gaps group into 1 turn
    assert len(doc.turns) == 1
    assert "İlk uzun konuşma bloğu." in doc.turns[0].text
    assert "Hı hı." in doc.turns[0].text

    # 4) Turn grouping splits when gap > 2.5s or speaker changes
    segs = [
        TranscriptSegment(start=0.0, end=2.0, timestamp_str="[00:00]", speaker="A", confidence=0.8, channel="mixed", text="Bir."),
        TranscriptSegment(start=3.0, end=4.0, timestamp_str="[00:03]", speaker="A", confidence=0.9, channel="mixed", text="İki."),
        TranscriptSegment(start=8.0, end=10.0, timestamp_str="[00:08]", speaker="A", confidence=0.85, channel="mixed", text="Üç."),
        TranscriptSegment(start=10.5, end=12.0, timestamp_str="[00:10]", speaker="B", confidence=0.9, channel="mixed", text="Dört."),
    ]
    turns = group_segments_into_turns(segs, max_gap_sec=2.5)
    assert len(turns) == 3
    assert turns[0].text == "Bir. İki."
    assert turns[1].text == "Üç."
    assert turns[2].speaker == "B"


def test_speaker_rename_patch_and_settings_endpoints(tmp_path: Path) -> None:
    """Verify PATCH /api/jobs/{job_id}/speakers and /api/settings/* security."""
    workspace = tmp_path / "ws_api"
    app = create_app(workspace_dir=workspace, start_worker=False)
    app.state.job_store.create_job(
        job_id="job_ren",
        title="Rename Test",
        source_type="uploaded_file",
        status=JobStatus.READY_FOR_AGENT,
    )
    t_path = workspace / "jobs" / "job_ren" / "transcript.json"
    t_path.parent.mkdir(parents=True, exist_ok=True)
    doc = TranscriptDocument(
        job_id="job_ren",
        language="tr",
        duration_sec=10.0,
        hardware_tier="gpu_mid_sequential",
        model_used="small",
        segments=[
            TranscriptSegment(
                start=0.0,
                end=4.0,
                timestamp_str="[00:00]",
                speaker="Konuşmacı 1",
                confidence=0.8,
                channel="mixed",
                text="Merhaba ekip.",
            ),
            TranscriptSegment(
                start=5.0,
                end=9.0,
                timestamp_str="[00:05]",
                speaker="Konuşmacı 2",
                confidence=0.75,
                channel="mixed",
                text="Selamlar.",
            ),
        ],
    )
    t_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")

    with (
        TestClient(app, client=("127.0.0.1", 50010)) as local_client,
        TestClient(app, client=("192.168.1.99", 50011)) as lan_client,
    ):
        # PATCH speaker rename atomically updates segments & turns
        res = local_client.patch(
            "/api/jobs/job_ren/speakers",
            json={"old_name": "Konuşmacı 1", "new_name": "Deniz"},
        )
        assert res.status_code == 200, res.text
        updated = res.json()
        assert updated["segments"][0]["speaker"] == "Deniz"
        assert updated["segments"][1]["speaker"] == "Konuşmacı 2"
        assert updated["turns"][0]["speaker"] == "Deniz"
        assert updated["turns"][1]["speaker"] == "Konuşmacı 2"

        # Runtime secrets endpoint is localhost-only and never leaks keys to disk
        lan_res = lan_client.post(
            "/api/settings/runtime-secrets",
            json={"stt_keys": {"groq": "secret"}},
        )
        assert lan_res.status_code == 403

        ok_res = local_client.post(
            "/api/settings/runtime-secrets",
            json={"stt_keys": {"groq": "gsk_ram_only"}, "llm_keys": {"groq": "gsk_llm_ram"}},
        )
        assert ok_res.status_code == 200
        assert "groq" in ok_res.json()["stt_providers_loaded"]
        assert "groq" in ok_res.json()["llm_providers_loaded"]
        assert "gsk_ram_only" not in ok_res.text

        # Save STT settings and check preflight reflects cloud STT consistently
        stt_save = local_client.post(
            "/api/settings/stt",
            json={
                "mode": "remote_api",
                "provider": "groq",
                "model": "whisper-large-v3-turbo",
                "vocabulary_prompt": "MeetingCore",
                "fallback_to_local": True,
            },
        )
        assert stt_save.status_code == 200
        assert stt_save.json()["has_runtime_key"] is True

        pre = local_client.get("/api/preflight")
        assert pre.status_code == 200
        assert pre.json()["active_stt_mode"] == "remote_api"
        assert pre.json()["active_stt_provider"] == "groq"
        assert pre.json()["active_stt_model"] == "whisper-large-v3-turbo"


def test_mcp_and_byok_contextual_transcript_repair_preserves_raw_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MCP submit_repaired_transcript and POST /api/jobs/{id}/repair preserve raw_text and log corrections."""
    workspace = tmp_path / "ws_repair"
    app = create_app(workspace_dir=workspace, start_worker=False)
    app.state.job_store.create_job(
        job_id="job_rep",
        title="Repair Test",
        source_type="uploaded_file",
        status=JobStatus.READY_FOR_AGENT,
    )

    t_path = workspace / "jobs" / "job_rep" / "transcript.json"
    t_path.parent.mkdir(parents=True, exist_ok=True)
    initial_segs = [
        TranscriptSegment(
            start=0.0,
            end=4.5,
            timestamp_str="[00:00]",
            speaker="Deniz",
            confidence=0.88,
            channel="mixed",
            text="Miting kor ve fest api entegrasyonu bitti.",
        )
    ]
    initial_doc = TranscriptDocument(
        job_id="job_rep",
        language="tr",
        duration_sec=5.0,
        hardware_tier="gpu_mid_sequential",
        model_used="small",
        segments=initial_segs,
        turns=group_segments_into_turns(initial_segs),
    )
    t_path.write_text(initial_doc.model_dump_json(indent=2), encoding="utf-8")

    # 1) MCP tool: submit_repaired_transcript
    mcp_service = MeetingCoreMcpService(
        workspace_dir=workspace,
        vault_root=tmp_path / "vault",
    )
    mcp_result = mcp_service.submit_repaired_transcript(
        job_id="job_rep",
        repaired_turns=[
            {
                "turn_id": "turn_001",
                "repaired_text": "MeetingCore ve FastAPI entegrasyonu bitti.",
                "corrections": [
                    {"original": "Miting kor", "corrected": "MeetingCore", "reason": "Özel proje adı"},
                    {"original": "fest api", "corrected": "FastAPI", "reason": "Teknik terim"},
                ],
            }
        ],
    )
    assert mcp_result["repaired"] is True
    assert mcp_result["corrections_count"] == 2

    saved_after_mcp = TranscriptDocument.model_validate(
        json.loads(t_path.read_text(encoding="utf-8"))
    )
    assert saved_after_mcp.repaired is True
    assert saved_after_mcp.turns[0].raw_text == "Miting kor ve fest api entegrasyonu bitti."
    assert saved_after_mcp.turns[0].text == "MeetingCore ve FastAPI entegrasyonu bitti."
    assert len(saved_after_mcp.turns[0].corrections) == 2

    # 2) REST endpoint: POST /api/jobs/{job_id}/repair (mocked BYOK LLM)
    def _mock_repair_transcript(self: ByokRunner, **_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "turn_id": "turn_001",
                "repaired_text": "MeetingCore ve FastAPI entegrasyonu tamamen bitti.",
                "corrections": [
                    {
                        "original": "Miting kor",
                        "corrected": "MeetingCore",
                        "reason": "Sözlük eşleşmesi",
                    }
                ],
            }
        ]

    monkeypatch.setattr(ByokRunner, "repair_transcript", _mock_repair_transcript)

    with TestClient(app, client=("127.0.0.1", 50020)) as client:
        client.post(
            "/api/settings/runtime-secrets",
            json={"llm_keys": {"groq": "gsk_test_llm"}},
        )
        res = client.post(
            "/api/jobs/job_rep/repair",
            json={
                "provider": "groq",
                "model": "llama-3.3-70b-versatile",
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["repaired"] is True
        assert data["turns"][0]["raw_text"] == "Miting kor ve fest api entegrasyonu bitti."
        assert data["turns"][0]["text"] == "MeetingCore ve FastAPI entegrasyonu tamamen bitti."
        assert data["turns"][0]["corrections"][0]["corrected"] == "MeetingCore"


def test_audio_stream_and_waveform_endpoints(tmp_path: Path) -> None:
    """Verify GET /api/jobs/{id}/audio and GET /api/jobs/{id}/waveform return valid audio and peaks."""
    workspace = tmp_path / "ws_wave"
    wav_path = workspace / "recordings" / "job_wave" / "audio_16k.wav"
    _write_sine_wav(wav_path, duration_sec=3.0, freq_hz=440.0)

    app = create_app(workspace_dir=workspace, start_worker=False)
    app.state.job_store.create_job(
        job_id="job_wave",
        title="Waveform Test",
        source_type="uploaded_file",
        status=JobStatus.READY_FOR_AGENT,
        merged_path=str(wav_path),
        duration_sec=3.0,
    )

    with TestClient(app, client=("127.0.0.1", 50030)) as client:
        audio_res = client.get("/api/jobs/job_wave/audio")
        assert audio_res.status_code == 200
        assert audio_res.headers["content-type"].startswith("audio/wav")
        assert len(audio_res.content) > 1000

        wave_res = client.get("/api/jobs/job_wave/waveform?buckets=80")
        assert wave_res.status_code == 200
        payload = wave_res.json()
        assert payload["job_id"] == "job_wave"
        assert payload["duration_sec"] == pytest.approx(3.0, abs=0.1)
        assert len(payload["peaks"]) == 80
        assert all(0.0 <= p <= 1.0 for p in payload["peaks"])
