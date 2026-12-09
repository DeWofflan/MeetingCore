"""Unified verification test suite for MeetingCore v0.5 (Package 1).

Covers:
1. FFmpeg dynaudnorm acoustic preprocessing (boosts quiet speech, preserves original WAV).
2. Word-level timestamp tightening and turn sub-segment/word preservation.
3. Hybrid remote_api STT mock HTTP (verbose_json + vocabulary_prompt + local ECAPA + fallback).
4. Global hierarchical clustering via scipy (unifies same voice across start/end, <1.8s never splits).
5. Persistent embeddings.npz + zero-cost POST /api/jobs/{job_id}/rematch preserving repairs.
6. Localhost-only GET /api/jobs/{job_id}/audio Range seek (206 Partial Content + Content-Range).
7. PATCH /api/jobs/{job_id}/speakers, MCP submit_repaired_transcript, and POST /api/jobs/{job_id}/repair.
"""

from __future__ import annotations

import hashlib
import json
import math
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
from fastapi.testclient import TestClient

from engine.api.main import create_app
from engine.audio.hardware import GpuInfo, HardwareProfile, HardwareProfiler
from engine.audio.pipeline_local import (
    SequentialLocalAudioPipeline,
    TranscriptDocument,
    TranscriptSegment,
    TranscriptWord,
    group_segments_into_turns,
    tighten_segment_timestamps,
)
from engine.audio.stt_remote import (
    RemoteSttClient,
    RuntimeSecretsStore,
    SttConfigStore,
    SttSettings,
    preprocess_audio_for_stt,
)
from engine.audio.voiceprint import (
    SpeakerProfileStore,
    cluster_and_match_segments,
    load_wav_mono_16k,
)
from engine.mcp.server import MeetingCoreMcpService
from engine.queue.models import Job, JobStatus
from engine.queue.pipeline import CancellationToken


def _write_sine_wav(
    path: Path,
    *,
    duration_sec: float = 3.0,
    freq_hz: float = 440.0,
    amplitude: float = 0.25,
    sample_rate: int = 16000,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(duration_sec * sample_rate)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    samples = amplitude * np.sin(2.0 * math.pi * freq_hz * t)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mock_hardware_profiler() -> HardwareProfiler:
    class _MockProfiler(HardwareProfiler):
        def profile(self) -> HardwareProfile:
            return HardwareProfile(
                tier_level=1,
                tier_id="gpu_mid_sequential",
                tier_label="Seviye 1 (4-6 GB VRAM)",
                sequential_loading=True,
                recommended_whisper="small",
                whisper_alternatives=["small", "medium"],
                compute_type="int8",
                execution_mode="sequential_gpu",
                system_ram_total_mb=16384,
                system_ram_available_mb=8192,
                gpu=GpuInfo(
                    detected=True,
                    name="Test GPU 4GB",
                    total_vram_mb=4096,
                    free_vram_mb=3500,
                    driver_version="550.0",
                ),
                notes="mock",
            )

    return _MockProfiler()


# ---------------------------------------------------------------------------
# 1. FFmpeg dynaudnorm acoustic preprocessing (boosts quiet audio, raw WAV untouched)
# ---------------------------------------------------------------------------


def test_dynaudnorm_preprocessing_boosts_quiet_audio_and_preserves_raw_wav(
    tmp_path: Path,
) -> None:
    raw_wav = _write_sine_wav(
        tmp_path / "quiet_raw.wav",
        duration_sec=2.5,
        freq_hz=350.0,
        amplitude=0.03,
    )
    raw_hash_before = _sha256(raw_wav)
    raw_audio, _ = load_wav_mono_16k(raw_wav)
    raw_rms = float(np.sqrt(np.mean(raw_audio * raw_audio)))

    cleaned_wav = preprocess_audio_for_stt(raw_wav, tmp_path / "cleaned_16k.wav")
    assert cleaned_wav.exists()

    cleaned_audio, sr = load_wav_mono_16k(cleaned_wav)
    assert sr == 16000
    cleaned_rms = float(np.sqrt(np.mean(cleaned_audio * cleaned_audio)))

    # dynaudnorm must noticeably boost quiet audio while leaving raw WAV byte-identical
    assert cleaned_rms > raw_rms * 2.0
    assert _sha256(raw_wav) == raw_hash_before


# ---------------------------------------------------------------------------
# 2. Word-level timestamp tightening & turn sub-segment/word preservation
# ---------------------------------------------------------------------------


def test_word_timestamp_tightening_and_turn_subsegment_preservation() -> None:
    words_1 = [
        TranscriptWord(word="Merhaba", start=1.42, end=1.85),
        TranscriptWord(word="ekip", start=1.88, end=2.24),
    ]
    tight_s, tight_e = tighten_segment_timestamps(0.0, 3.1, words_1)
    assert tight_s == 1.42
    assert tight_e == 2.24

    words_2 = [
        TranscriptWord(word="Planı", start=3.10, end=3.55),
        TranscriptWord(word="başlatalım.", start=3.60, end=4.15),
    ]
    segs = [
        TranscriptSegment(
            start=tight_s,
            end=tight_e,
            timestamp_str="[00:01]",
            speaker="Deniz",
            confidence=0.91,
            channel="room_mic",
            text="Merhaba ekip",
            words=words_1,
        ),
        TranscriptSegment(
            start=3.10,
            end=4.15,
            timestamp_str="[00:03]",
            speaker="Deniz",
            confidence=0.89,
            channel="room_mic",
            text="Planı başlatalım.",
            words=words_2,
        ),
    ]
    turns = group_segments_into_turns(segs)
    assert len(turns) == 1
    turn = turns[0]
    assert turn.start == 1.42
    assert turn.end == 4.15
    assert len(turn.segments) == 2
    assert turn.segments[0].start == 1.42
    assert len(turn.segments[0].words) == 2
    assert turn.segments[1].words[1].word == "başlatalım."


# ---------------------------------------------------------------------------
# 3. Hybrid remote_api STT mock HTTP (verbose_json + vocab + ECAPA + fallback)
# ---------------------------------------------------------------------------


def test_remote_api_stt_verbose_json_word_timestamps_and_local_fallback(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    wav_path = _write_sine_wav(ws / "recordings" / "job_hyb" / "audio.wav", duration_sec=6.0)

    speaker_store = SpeakerProfileStore(voiceprints_dir=ws / "voiceprints")
    speaker_store.enroll_speaker("Selin", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), 20.0)

    stt_store = SttConfigStore(ws)
    stt_store.save(
        SttSettings(
            mode="remote_api",
            provider="groq",
            model="whisper-large-v3-turbo",
            language="tr",
            vocabulary_prompt="MeetingCore, FastAPI, Selin",
            fallback_to_local=True,
        )
    )
    secrets = RuntimeSecretsStore()
    secrets.set_stt_key("groq", "gsk_unit_test_token")

    captured: list[dict[str, Any]] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        body_text = request.read().decode("utf-8", errors="ignore")
        captured.append({"url": str(request.url), "body": body_text})
        return httpx.Response(
            200,
            json={
                "language": "tr",
                "segments": [
                    {
                        "start": 0.0,
                        "end": 3.0,
                        "text": "MeetingCore sürümü hazır.",
                        "words": [
                            {"word": "MeetingCore", "start": 0.85, "end": 1.45},
                            {"word": "sürümü", "start": 1.50, "end": 1.95},
                            {"word": "hazır.", "start": 2.00, "end": 2.45},
                        ],
                    }
                ],
            },
        )

    class _MockExtractor:
        def load(self) -> None:
            return None

        def extract(self, _wav: Path | str, **_kw: Any) -> np.ndarray:
            return np.array([0.99, 0.05, 0.0, 0.0], dtype=np.float32)

        def unload(self) -> None:
            return None

    client = httpx.Client(transport=httpx.MockTransport(_ok_handler))
    pipeline = SequentialLocalAudioPipeline(
        workspace_dir=ws,
        speaker_store=speaker_store,
        hardware_profiler=_mock_hardware_profiler(),
        embedding_extractor_factory=_MockExtractor,
        vram_cleaner=lambda: None,
        cuda_available_fn=lambda: True,
        secrets_store=secrets,
        stt_config_store=stt_store,
        remote_stt_client=RemoteSttClient(http_client=client),
    )

    job = Job(
        id="job_hyb",
        title="Hibrit Test",
        source_type="uploaded_file",
        status=JobStatus.PROCESSING_AUDIO,
        merged_path=str(wav_path),
        duration_sec=6.0,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )
    pipeline.process(job, CancellationToken(), lambda _p: None)
    client.close()

    assert len(captured) == 1
    assert "Toplantı terimleri ve isimler: MeetingCore, FastAPI, Selin" in captured[0]["body"]
    assert "timestamp_granularities[]" in captured[0]["body"]
    assert "verbose_json" in captured[0]["body"]

    doc = TranscriptDocument.model_validate(
        json.loads((ws / "jobs" / "job_hyb" / "transcript.json").read_text(encoding="utf-8"))
    )
    assert doc.stt_engine_used == "groq/whisper-large-v3-turbo"
    assert doc.fallback_reason is None
    assert doc.segments[0].speaker == "Selin"
    # Segment start/end tightened to first/last word timestamps
    assert doc.segments[0].start == 0.85
    assert doc.segments[0].end == 2.45
    assert len(doc.turns[0].segments[0].words) == 3

    # Network failure triggers automatic local fallback
    def _fail_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "upstream unavailable"})

    class _LocalFallbackWhisper:
        def transcribe(self, _audio: Any, **_kw: Any) -> tuple[list[Any], Any]:
            seg = SimpleNamespace(
                start=0.0,
                end=2.5,
                text="Yerel yedek aktif.",
                words=[
                    SimpleNamespace(word="Yerel", start=0.4, end=0.9),
                    SimpleNamespace(word="yedek", start=0.95, end=1.4),
                    SimpleNamespace(word="aktif.", start=1.45, end=1.9),
                ],
            )
            return [seg], SimpleNamespace(language="tr")

    fail_client = httpx.Client(transport=httpx.MockTransport(_fail_handler))
    fb_pipeline = SequentialLocalAudioPipeline(
        workspace_dir=ws,
        speaker_store=speaker_store,
        hardware_profiler=_mock_hardware_profiler(),
        whisper_factory=lambda *_args: _LocalFallbackWhisper(),
        embedding_extractor_factory=_MockExtractor,
        vram_cleaner=lambda: None,
        cuda_available_fn=lambda: True,
        secrets_store=secrets,
        stt_config_store=stt_store,
        remote_stt_client=RemoteSttClient(http_client=fail_client),
    )
    fb_job = job.model_copy(update={"id": "job_hyb_fb"})
    fb_pipeline.process(fb_job, CancellationToken(), lambda _p: None)
    fail_client.close()

    fb_doc = TranscriptDocument.model_validate(
        json.loads((ws / "jobs" / "job_hyb_fb" / "transcript.json").read_text(encoding="utf-8"))
    )
    assert fb_doc.stt_fallback_used is True
    assert "(fallback)" in fb_doc.stt_engine_used
    assert fb_doc.fallback_reason is not None
    assert fb_doc.segments[0].start == 0.4
    assert fb_doc.segments[0].end == 1.9


# ---------------------------------------------------------------------------
# 4. Global scipy hierarchical clustering (same speaker across start/end + <1.8s rule)
# ---------------------------------------------------------------------------


def test_scipy_global_clustering_unifies_distant_segments_and_short_never_splits() -> None:
    vec_a1 = np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32)
    vec_b1 = np.array([0.0, 1.0, 0.05, 0.0], dtype=np.float32)
    vec_short_noisy = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)  # < 1.8s outlier
    vec_a2 = np.array([0.98, 0.08, 0.0, 0.0], dtype=np.float32)  # same person A at end

    res = cluster_and_match_segments(
        embeddings=[vec_a1, vec_b1, vec_short_noisy, vec_a2],
        starts=[0.0, 10.0, 15.0, 60.0],
        ends=[3.0, 13.0, 15.9, 63.5],  # seg 2 is 0.9s (< 1.8s)
        channels=["mixed", "mixed", "mixed", "mixed"],
        enrolled_cache=[],
        match_threshold=0.45,
    )

    # Start and end utterances of speaker A must unify into Konuşmacı 1
    assert res.labels[0] == "Konuşmacı 1"
    assert res.labels[3] == "Konuşmacı 1"
    assert res.labels[1] == "Konuşmacı 2"
    # Short (<1.8s) outlier must NEVER open Konuşmacı 3; inherits nearest neighbor (Konuşmacı 2)
    assert res.labels[2] == "Konuşmacı 2"
    assert "Konuşmacı 3" not in res.labels
    assert res.cluster_centroids.shape[0] == 2


# ---------------------------------------------------------------------------
# 5. Persistent embeddings.npz + zero-cost POST /api/jobs/{job_id}/rematch
# ---------------------------------------------------------------------------


def test_embeddings_npz_and_zero_cost_rematch_preserves_repairs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    wav_path = _write_sine_wav(ws / "recordings" / "job_rm" / "audio.wav", duration_sec=8.0)

    app = create_app(workspace_dir=ws, start_worker=False)
    job_store = app.state.job_store
    speaker_store = app.state.speaker_store

    job = job_store.create_job(
        job_id="job_rm",
        title="Rematch Test",
        source_type="uploaded_file",
        status=JobStatus.PROCESSING_AUDIO,
        merged_path=str(wav_path),
        duration_sec=8.0,
    )

    class _TwoSpeakerWhisper:
        def transcribe(self, _audio: Any, **_kw: Any) -> tuple[list[Any], Any]:
            return [
                SimpleNamespace(
                    start=0.0,
                    end=2.5,
                    text="İlk konuşmacı başlıyor.",
                    words=[
                        SimpleNamespace(word="İlk", start=0.2, end=0.5),
                        SimpleNamespace(word="konuşmacı", start=0.6, end=1.2),
                        SimpleNamespace(word="başlıyor.", start=1.3, end=2.3),
                    ],
                ),
                SimpleNamespace(
                    start=4.0,
                    end=6.5,
                    text="İkinci kişi yanıt veriyor.",
                    words=[
                        SimpleNamespace(word="İkinci", start=4.1, end=4.6),
                        SimpleNamespace(word="kişi", start=4.7, end=5.0),
                        SimpleNamespace(word="yanıt", start=5.1, end=5.6),
                        SimpleNamespace(word="veriyor.", start=5.7, end=6.4),
                    ],
                ),
            ], SimpleNamespace(language="tr")

    class _TwoSpeakerExtractor:
        def load(self) -> None:
            return None

        def extract(self, _wav: Path | str, start_sec: float = 0.0, **_kw: Any) -> np.ndarray:
            if start_sec < 3.0:
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        def unload(self) -> None:
            return None

    pipeline = SequentialLocalAudioPipeline(
        workspace_dir=ws,
        speaker_store=speaker_store,
        hardware_profiler=_mock_hardware_profiler(),
        whisper_factory=lambda *_a: _TwoSpeakerWhisper(),
        embedding_extractor_factory=_TwoSpeakerExtractor,
        vram_cleaner=lambda: None,
        cuda_available_fn=lambda: False,
    )
    pipeline.process(job, CancellationToken(), lambda _p: None)

    emb_path = ws / "jobs" / "job_rm" / "embeddings.npz"
    assert emb_path.exists()

    # Apply a repair via MCP first to verify rematch preserves raw_text, text, corrections, words
    mcp_svc = MeetingCoreMcpService(workspace_dir=ws)
    mcp_svc.submit_repaired_transcript(
        job_id="job_rm",
        repaired_turns=[
            {
                "turn_id": "turn_001",
                "repaired_text": "İlk konuşmacı toplantıya başlıyor.",
                "corrections": [
                    {
                        "original": "başlıyor.",
                        "corrected": "toplantıya başlıyor.",
                        "reason": "Bağlam netleştirme",
                    }
                ],
            }
        ],
    )

    # Now enroll a new profile for cluster 0 ("Kaan") and call POST /rematch (0 VRAM, 0 API)
    speaker_store.enroll_speaker("Kaan", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), 20.0)

    with TestClient(app) as client:
        res = client.post("/api/jobs/job_rm/rematch")
        assert res.status_code == 200
        body = res.json()

    assert body["segments"][0]["speaker"] == "Kaan"
    assert body["segments"][1]["speaker"] == "Konuşmacı 1"
    assert body["turns"][0]["speaker"] == "Kaan"
    assert body["turns"][0]["raw_text"] == "İlk konuşmacı başlıyor."
    assert body["turns"][0]["text"] == "İlk konuşmacı toplantıya başlıyor."
    assert len(body["turns"][0]["corrections"]) == 1
    assert len(body["turns"][0]["segments"][0]["words"]) == 3


# ---------------------------------------------------------------------------
# 6. GET /api/jobs/{job_id}/audio Range: bytes=0-1023 -> 206 Partial Content
# ---------------------------------------------------------------------------


def test_audio_streaming_supports_http_range_206_partial_content(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    wav_path = _write_sine_wav(ws / "recordings" / "job_stream" / "combined.wav", duration_sec=2.0)

    app = create_app(workspace_dir=ws, start_worker=False)
    app.state.job_store.create_job(
        job_id="job_stream",
        title="Range Seek Test",
        source_type="uploaded_file",
        status=JobStatus.READY_FOR_AGENT,
        merged_path=str(wav_path),
        duration_sec=2.0,
    )

    with TestClient(app) as client:
        res = client.get(
            "/api/jobs/job_stream/audio",
            headers={"Range": "bytes=0-1023"},
        )
        assert res.status_code == 206
        assert res.headers.get("accept-ranges") == "bytes"
        content_range = res.headers.get("content-range", "")
        assert content_range.startswith("bytes 0-1023/")
        assert len(res.content) == 1024


# ---------------------------------------------------------------------------
# 7. PATCH /speakers, MCP submit_repaired_transcript, and POST /repair
# ---------------------------------------------------------------------------


def test_rename_speaker_mcp_repair_and_byok_repair_endpoint(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    ws = tmp_path / "ws"
    wav_path = _write_sine_wav(ws / "recordings" / "job_rep" / "audio.wav", duration_sec=3.0)
    app = create_app(workspace_dir=ws, start_worker=False)
    app.state.job_store.create_job(
        job_id="job_rep",
        title="Onarım Test",
        source_type="uploaded_file",
        status=JobStatus.READY_FOR_AGENT,
        merged_path=str(wav_path),
        duration_sec=3.0,
    )

    doc = TranscriptDocument(
        job_id="job_rep",
        language="tr",
        duration_sec=3.0,
        segments=[
            TranscriptSegment(
                start=0.5,
                end=2.5,
                timestamp_str="[00:00]",
                speaker="Konuşmacı 1",
                confidence=0.5,
                channel="room_mic",
                text="Fes api sunucusunu kurduk.",
            )
        ],
    )
    doc = doc.model_copy(update={"turns": group_segments_into_turns(doc.segments)})
    t_path = ws / "jobs" / "job_rep" / "transcript.json"
    t_path.parent.mkdir(parents=True, exist_ok=True)
    t_path.write_text(json.dumps(doc.model_dump(), ensure_ascii=False), encoding="utf-8")

    # 7a. PATCH /api/jobs/{job_id}/speakers
    with TestClient(app) as client:
        rename_res = client.patch(
            "/api/jobs/job_rep/speakers",
            json={"old_name": "Konuşmacı 1", "new_name": "Mert"},
        )
        assert rename_res.status_code == 200
        renamed = rename_res.json()
        assert renamed["segments"][0]["speaker"] == "Mert"
        assert renamed["turns"][0]["speaker"] == "Mert"

    # 7b. MCP submit_repaired_transcript
    mcp_svc = MeetingCoreMcpService(workspace_dir=ws)
    mcp_out = mcp_svc.submit_repaired_transcript(
        job_id="job_rep",
        repaired_turns=[
            {
                "turn_id": "turn_001",
                "repaired_text": "FastAPI sunucusunu kurduk.",
                "corrections": [
                    {"original": "Fes api", "corrected": "FastAPI", "reason": "Fonetik düzeltme"}
                ],
            }
        ],
    )
    assert mcp_out["repaired"] is True
    assert mcp_out["corrections_count"] == 1

    # 7c. POST /api/jobs/{job_id}/repair (mocked ByokRunner.repair_transcript)
    from engine.analysis.byok_runner import ByokRunner

    def _fake_repair(self: ByokRunner, **_kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "turn_id": "turn_001",
                "repaired_text": "FastAPI sunucusunu başarıyla kurduk.",
                "corrections": [
                    {
                        "original": "Fes api",
                        "corrected": "FastAPI",
                        "reason": "Teknik terim onarımı",
                    }
                ],
            }
        ]

    monkeypatch.setattr(ByokRunner, "repair_transcript", _fake_repair)

    with TestClient(app) as client:
        rep_res = client.post(
            "/api/jobs/job_rep/repair",
            json={
                "provider": "groq",
                "model": "llama-3.3-70b-versatile",
                "api_key": "gsk_mock_repair_key",
            },
        )
        assert rep_res.status_code == 200
        rep_body = rep_res.json()
        assert rep_body["repaired"] is True
        assert rep_body["turns"][0]["raw_text"] == "Fes api sunucusunu kurduk."
        assert rep_body["turns"][0]["text"] == "FastAPI sunucusunu başarıyla kurduk."
        assert rep_body["turns"][0]["corrections"][0]["corrected"] == "FastAPI"
